"""Strict command contract for the natural-language controller."""
import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.search import timed_search


class Command(BaseModel):
    """Allow only known visual operations and bounded arguments."""

    model_config = ConfigDict(extra='forbid', strict=True)
    action: Literal['ask', 'find', 'track', 'refine', 'clear', 'auto_on',
                    'auto_off', 'options', 'search_view', 'live_view', 'clarify',
                    'select_find', 'select_track', 'follow_focus', 'notify_loss',
                    'track_all', 'track_except', 'track_none', 'dialogue',
                    'update_detection', 'set_detection', 'search_detection', 'snapshot_find', 'detection_on', 'detection_off',
                    'motion_on', 'motion_off', 'motion_only', 'observation_stop',
                    'system_status', 'capabilities', 'camera_on', 'camera_off',
                    'tracking_on', 'tracking_off', 'rule_on', 'rule_off']
    target: str = Field(default='', max_length=1000)
    object_class: str = Field(default='', max_length=80)
    trajectory: bool | None = None
    verify_interval: int | None = Field(default=None, ge=0, le=120)
    message: str = Field(default='', max_length=1000)
    add: list[str] = Field(default_factory=list, max_length=32)
    remove: list[str] = Field(default_factory=list, max_length=32)

    @model_validator(mode='after')
    def check_arguments(self) -> 'Command':
        """Reject irrelevant or missing arguments."""
        if self.action in ('find', 'track', 'select_find', 'select_track', 'track_except') and not self.target.strip():
            raise ValueError('Target required')
        if self.target and self.action not in ('find', 'track', 'select_find', 'select_track', 'track_except'):
            raise ValueError('Unexpected target')
        if self.action in ('select_find', 'select_track', 'track_except'):
            if not re.fullmatch(r'[a-z][a-z0-9 -]{0,79}', self.object_class):
                raise ValueError('One English detector class required')
        elif self.object_class:
            raise ValueError('Unexpected detector class')
        if self.action == 'clarify' and not self.message.strip():
            raise ValueError('Clarification required')
        if self.message and self.action not in ('clarify', 'clear'):
            raise ValueError('Unexpected message')
        if self.action == 'options' and self.trajectory is None and self.verify_interval is None:
            raise ValueError('Options required')
        if self.action not in ('options', 'track') and (self.trajectory is not None or self.verify_interval is not None):
            raise ValueError('Unexpected options')
        operations = {'update_detection', 'set_detection', 'search_detection', 'snapshot_find'}
        if self.action in operations:
            required = {'add', 'remove'} if self.action == 'update_detection' else {'add'}
            if not required <= self.model_fields_set:
                raise ValueError('Missing detector arguments')
            for labels in (self.add, self.remove):
                if any(not re.fullmatch(r'[a-z][a-z0-9 -]{0,79}', label) for label in labels):
                    raise ValueError('Invalid English detector class')
                if len(labels) != len(set(labels)):
                    raise ValueError('Duplicate detector class')
            if set(self.add) & set(self.remove):
                raise ValueError('Conflicting detector classes')
            if self.action != 'update_detection' and (not self.add or self.remove):
                raise ValueError('Replacement requires nonempty add and no remove')
        elif {'add', 'remove'} & self.model_fields_set:
            raise ValueError('Unexpected detector arguments')
        return self


def parse_command(answer: str) -> Command:
    """Decode a single command; never execute model-generated text."""
    text = answer.strip()
    match = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', text, re.S)

    def unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate JSON field')
            result[key] = value
        return result

    raw = json.loads(match.group(1) if match else text, object_pairs_hook=unique_fields)
    if isinstance(raw, dict) and raw.get('action') == 'clarify' and ('message' not in raw or raw['message'] == ''):
        raw['message'] = 'Уточните, какой объект или действие вы имеете в виду.'
    return Command.model_validate(raw)


def router_prompt() -> str:
    """Read the current command policy from its editable configuration file."""
    path = Path(__file__).resolve().parents[1] / 'config/prompts/command_router.txt'
    try:
        prompt = path.read_text(encoding='utf-8').strip()
    except (OSError, UnicodeError) as exc:
        raise RuntimeError(f'Не удалось прочитать промпт маршрутизатора: {path}') from exc
    if not 1 <= len(prompt) <= 12000:
        raise RuntimeError('Недопустимая длина промпта маршрутизатора')
    return prompt


def context_messages(events: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Return a small bounded dialogue context, excluding system events."""
    return [{'role': role, 'content': str(e.get(key, ''))[:1000]}
            for e in [item for item in events if item.get('kind') == 'question'][-4:]
            for role, key in [('user', 'question'), ('assistant', 'answer')]]


def direct_question(text: str) -> bool:
    """Recognize common scene questions without an extra model call."""
    normalized = ' '.join(text.lower().replace('ё', 'е').strip(' ?.!').split())
    if normalized in {'что ты видишь', 'что ты сейчас видишь',
                      'что находится перед камерой', 'опиши изображение',
                      'опиши кадр', 'опиши текущую сцену', 'что на фото',
                      'опиши что видишь', 'опиши, что видишь',
                      'опиши что ты видишь', 'опиши, что ты видишь',
                      'describe what you see'}:
        return True
    return bool(re.fullmatch(
        r'опиши(?:те)?(?: подробно| кратко)?[ ,]+'
        r'(?:(?:что (?:ты )?видишь|что (?:находится |изображено )?|что есть)'
        r' *(?:на фото(?:графии)?|на изображении|в кадре)|'
        r'(?:это |текущее )?(?:фото(?:графию)?|изображение|кадр|сцену))'
        r'(?: подробно| кратко)?', normalized
    ) or re.fullmatch(
        r'describe (?:this |the )?(?:image|picture|photo|scene|frame)'
        r'(?: in detail| briefly)?', normalized
    ))


def question_fallback(text: str) -> bool:
    """Allow read-only recovery for recognizable questions, not control requests.

    Args:
        text: Original user request, never the router's generated text.

    Returns:
        Whether a failed route may be retried as a visual question.
    """
    normalized = ' '.join(text.lower().replace('ё', 'е').strip().split())
    if direct_question(normalized):
        return True
    # Conservative: ambiguous or compound control requests stay in the router.
    if re.search(
        r'\b(?:найди\w*|найти|отыщи\w*|следи\w*|следить|отслед\w*|'
        r'отслеж\w*|уточн\w*|прекрат\w*|останов\w*|начни\w*|начать|'
        r'включ\w*|выключ\w*|покажи\w*|показывай\w*|сними\w*|снять|'
        r'проверяй\w*|запомни\w*|сообщи\w*|траектори\w*|'
        r'добав\w*|убер\w*|удал\w*|ищи|дода\w*|прибери|шукай|'
        r'find|locate|track|follow|refine|clear|stop|start|enable|disable|'
        r'show|watch|remember|notify|add|remove|detect|search)\b', normalized
    ):
        return False
    return bool(re.match(
        r'^(?:что|кто|сколько|како[йея]|какие|каких|где|есть ли|видно ли|'
        r'видишь ли|почему|как выглядит|опиши(?:те)?|расскажи(?:те)?|'
        r'можешь ли ты описать|можешь описать|'
        r'what|who|how many|how much|where|is there|are there|'
        r'is anyone|does|do you see|describe|list|can you describe)\b',
        normalized
    ))


def preserve_follow_intent(command: Command, text: str) -> Command:
    """Preserve an explicit positive find-and-follow conjunction."""
    if command.action != 'select_find':
        return command
    normalized = ' '.join(text.lower().replace('ё', 'е').split())
    if re.search(r'\b(?:найди|отыщи|find|locate)\b.*?\b(?:и|and)\s+(?:следи|отслеживай|отследи|сопровождай|follow|track)\b', normalized) and not re.search(r'\b(?:не|not|never|без|without)\b', normalized):
        return Command(action='select_track', target=command.target, object_class=command.object_class)
    return command


def scope_command(text: str) -> Command | None:
    """Recognize unambiguous scope changes without relying on dialogue history."""
    normalized = ' '.join(text.lower().replace('ё', 'е').strip(' .!?').split())
    if normalized in {'следи за всеми', 'следи за всеми людьми', 'follow everyone',
                      'track everyone', 'track all', 'следи за всеми объектами'}:
        return Command(action='track_all')
    if normalized in {'прекрати сопровождение', 'прекрати отслеживание',
                      'прекрати следить за всеми', 'stop tracking', 'stop following'}:
        return Command(action='track_none')
    match = re.fullmatch(r'(?:следи|отслеживай|сопровождай) за всеми(?: людьми)?[,]? кроме (.+)', normalized)
    if match and re.fullmatch(r'(?:человека|мужчины|женщины)(?: .+)?', match[1]):
        return Command(action='track_except', target=match[1], object_class='person')
    return None


def guard_scope(command: Command, text: str) -> Command:
    """Do not execute a destructive misroute for an explicit exclusion."""
    explicit = scope_command(text)
    if explicit is not None:
        return explicit
    if re.search(r'\b(?:кроме|except)\b', text.lower()) and command.action not in ('track_except', 'clarify', 'ask'):
        return Command(action='clarify', message='Уточните, какой объект нужно исключить из сопровождения.')
    return command


def guard_search(command: Command, text: str) -> Command:
    """Prevent an explicit one-shot request from changing continuous settings."""
    if timed_search(text):
        return Command(action='clarify', message='Поиск с ограничением времени пока не поддерживается. Укажите разовый поиск без таймера.')
    normalized = ' '.join(text.casefold().split())
    if re.match(r'^(?:ищи|шукай|look for)\b', normalized) and command.action == 'snapshot_find':
        return Command(action='search_detection', add=command.add)
    if not re.match(r'^(?:найди|отыщи|знайди|find|locate|выдели все|покажи,? где)\b', normalized):
        return command
    if re.search(r'\b(?:следи|отслеживай|сопровождай|follow|track|стеж)\b', normalized):
        return command
    if command.action == 'search_detection':
        return Command(action='snapshot_find', add=command.add)
    if command.action == 'select_find' and re.match(r'^(?:найди|отыщи|знайди|find|выдели) (?:все|всі|усі|all)\b', normalized):
        if re.fullmatch(r'(?:найди|отыщи|знайди|find|выдели) (?:все|всі|усі|all) [\w-]+[.!]?', normalized):
            return Command(action='snapshot_find', add=[command.object_class])
        return Command(action='clarify', message='Уточните общий поиск или выбор конкретных объектов по признаку.')
    if command.action in ('set_detection', 'update_detection', 'detection_on', 'detection_off',
                          'select_track', 'track_all', 'track_none'):
        return Command(action='clarify', message='Уточните запрос разового поиска: постоянные настройки не изменены.')
    return command


def guard_detection(command: Command, text: str) -> Command:
    """Reject known unsafe interpretations of negated detector commands.

    This is a conservative guard, not a general natural-language verifier.
    """
    if command.action not in ('update_detection', 'set_detection', 'search_detection',
                              'detection_on', 'detection_off'):
        return command
    normalized = text.lower().replace('’', "'")
    negated_add = re.compile(r"\b(?:не\s+(?:добав\w*|дода\w*)|(?:not|don't|do not)\s+add)\b")
    negated_remove = re.compile(r"\b(?:не\s+(?:удал\w*|убира\w*|убери|прибира\w*|прибери)|(?:not|don't|do not)\s+remove)\b")
    if negated_add.search(normalized):
        positive_add = re.search(r'\b(?:добав\w*|дода\w*|add)\b', negated_add.sub('', normalized))
        if command.action != 'update_detection' or command.remove or (command.add and not positive_add):
            return Command(action='clarify', message='Уточните, какие объекты нужно именно добавить или удалить из поиска.')
    if negated_remove.search(normalized):
        if command.action != 'update_detection' or command.remove:
            return Command(action='clarify', message='Уточните, какие объекты нужно именно удалить из поиска.')
    return command


def guard_subsystem(command: Command, text: str) -> Command:
    """Fail closed on explicit subsystem conflicts and ambiguous bare toggles.

    This is a narrow safety guard, not a general semantic parser. Exact motion
    controls can be recovered even if the model picked the wrong action.
    """
    normalized = ' '.join(text.casefold().replace('ё', 'е').strip(' .!?').split())
    if normalized in {'выключи', 'включи', 'останови', 'запусти',
                      'вимкни', 'увімкни', 'stop', 'start', 'enable', 'disable'}:
        return Command(action='clarify', message='Уточните, какую подсистему нужно включить или выключить.')
    # Only recover a single, explicit motion toggle, not an arbitrary compound request.
    match = re.fullmatch(
        r'(включи|запусти|выключи|останови|увімкни|вимкни|enable|disable|start|stop) '
        r'(только |лише |only )?'
        r'(?:автодетекцию движения|автоопределение движения|детектор движения(?: opencv)?|'
        r'обнаружение движения|определение движения|motion(?: движения)?|opencv|движение|'
        r'детектор руху(?: opencv)?|виявлення руху|рух|motion detection|motion detector)'
        r'(?: в кадре| у кадрі)?', normalized)
    if match:
        positive = match[1] in {'включи', 'запусти', 'увімкни', 'enable', 'start'}
        action = 'motion_only' if positive and match[2] else 'motion_on' if positive else 'motion_off'
        if not positive and match[2]:
            action = 'motion_off'
        return Command(action=action)
    if normalized in {'следи за движением', 'следи за движением, обнаруживай изменения в кадре',
                      'стеж за рухом', 'watch for motion', 'detect motion', 'detect movement',
                      'обнаруживай движение', 'виявляй рух', 'detect motion in frame'}:
        return Command(action='motion_on')
    if normalized in {'какие подсистемы включены', 'какие объекты ты сейчас ищешь',
                      'какие объекты ты ищешь', 'какие предметы ты сейчас ищешь',
                      'что у тебя сейчас включено', 'какие подсистемы у тебя сейчас включены и какие объекты ты ищешь',
                      'system status', 'what are you looking for'}:
        return Command(action='system_status')
    if normalized in {'что ты умеешь', 'привет, что ты умеешь', 'привет! что ты умеешь',
                      'what can you do', 'що ти вмієш'}:
        return Command(action='capabilities')
    # A broader motion request is still routed by the model; reject conflicting
    # control actions rather than guessing how a compound command should execute.
    motion_target = re.search(r'\b(?:motion|opencv|движени\w*|руху|рух|movement)\b', normalized)
    toggle = re.match(r'^(?:пожалуйста[ ,]+)?(?:включ\w*|выключ\w*|запус\w*|останов\w*|'
                      r'увімк\w*|вимк\w*|enable|disable|start|stop)\b', normalized)
    mutating = {'motion_on', 'motion_off', 'motion_only', 'camera_on', 'camera_off',
                'tracking_on', 'tracking_off', 'rule_on', 'rule_off', 'auto_on', 'auto_off',
                'detection_on', 'detection_off', 'observation_stop', 'search_detection',
                'set_detection', 'update_detection', 'snapshot_find', 'track_all', 'track_none', 'clear'}
    if motion_target and toggle and command.action in mutating - {'motion_on', 'motion_off', 'motion_only', 'rule_on', 'rule_off'}:
        return Command(action='clarify', message='Уточните, нужно ли управлять Motion (OpenCV) или другой подсистемой.')
    # Exclusive/global actions have wider effects than a single sensor toggle.
    if command.action == 'motion_only' and (not motion_target or not re.search(
            r'\b(?:только|лишь|лише|тільки|only|solely)\b', normalized)):
        return Command(action='clarify', message='Уточните, нужно ли оставить только Motion и остановить другие анализаторы.')
    if command.action == 'observation_stop' and not re.search(
            r'\b(?:все|всю|всех|всього|усі|всі|all|everything)\b', normalized):
        return Command(action='clarify', message='Уточните, нужно ли остановить все анализаторы или одну подсистему.')
    if command.action in {'motion_on', 'motion_off', 'motion_only', 'camera_on', 'camera_off',
                          'tracking_on', 'tracking_off', 'rule_on', 'rule_off',
                          'auto_on', 'auto_off', 'detection_on', 'detection_off', 'observation_stop'} and re.search(
            r"\b(?:не\s+(?:включ\w*|выключ\w*|запус\w*|останов\w*|увімк\w*|вимк\w*)|don't|do not|never)\b", normalized):
        return Command(action='clarify', message='Уточните, нужно ли менять состояние подсистемы.')
    return command
