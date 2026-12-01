"""Deterministic first-stage commands, independent of language-model availability."""
import re
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class LocalCommand:
    """Represent an explicit local command and its bounded arguments."""

    action: Literal['set', 'search', 'add', 'remove', 'start', 'stop']
    classes: tuple[str, ...] = ()


ALIASES = {
    'person': 'человек люди людей человека людях людина людини людину осіб',
    'eyeglasses': 'очки очков окуляры окуляри окулярів',
    'hand': 'рука руки рук руку кисть кисти долоня долоні долонь',
    'cup': 'кружка кружки кружек кружку чашка чашки чашек чашку чашок горнятко горнятка',
    'bottle': 'бутылка бутылки бутылок бутылку пляшка пляшки пляшок',
    'monitor': 'монитор мониторы мониторов монітор монітори моніторів',
    'keyboard': 'клавиатура клавиатуры клавіатура клавіатури',
    'computer mouse': 'мышь мышки мышку миша мишки мишку',
    'mobile phone': 'телефон телефоны телефонов телефони телефонів смартфон смартфоны смартфони',
    'chair': 'стул стулья стульев стілець стільці стільців',
    'office chair': 'кресло кресла крісло крісла',
    'table': 'стол столы столов стіл столи столів',
    'window': 'окно окна окон вікно вікна вікон',
    'door': 'дверь двери дверей двері дверей',
    'backpack': 'рюкзак рюкзаки рюкзаков рюкзаків',
    'dog': 'собака собаки собак пес пси',
    'cat': 'кот кошка кошки коты кіт коти кішка кішки',
    'car': 'машина машины автомобиль автомобили автомобілі авто',
    'flower': 'цветок цветы квітка квіти',
    'book': 'книга книги книг книжка книжки',
    'laptop': 'ноутбук ноутбуки ноутбуков ноутбуків',
}
WORDS = {word: label for label, words in ALIASES.items() for word in words.split()}
WORDS.update({'мобильный телефон': 'mobile phone', 'мобильные телефоны': 'mobile phone',
              'мобільні телефони': 'mobile phone', 'компьютерная мышь': 'computer mouse',
              'комп’ютерна миша': 'computer mouse', 'кисть руки': 'hand',
              'human hand': 'hand', 'glasses': 'eyeglasses', 'computer monitor': 'monitor'})
# Common English variants returned by the semantic router. Unknown classes stay open.
WORDS.update({'phone': 'mobile phone', 'phones': 'mobile phone',
              'mobile phones': 'mobile phone', 'smartphone': 'mobile phone',
              'smartphones': 'mobile phone', 'bottles': 'bottle',
              'plastic bottles': 'plastic bottle', 'cups': 'cup', 'mug': 'cup', 'mugs': 'cup',
              'pens': 'pen', 'ballpoint pens': 'ballpoint pen', 'pencils': 'pencil',
              'screwdrivers': 'screwdriver', 'watches': 'watch', 'keys': 'key',
              'computer mice': 'computer mouse', 'people': 'person', 'persons': 'person'})
PREFIXES = (
    ('remove', r'(?:больше не ищи|не ищи|убери из поиска|исключи из поиска|не шукай|прибери з пошуку|remove from detection|stop detecting)'),
    ('add', r'(?:добавь к поиску|добавь к детекции|добавь классы|додай до пошуку|додай класи|add to detection|add classes)'),
    ('set', r'(?:классы|класи|classes)'),
    ('search', r'(?:ищи|детектируй|обнаруживай|шукай|детектуй|виявляй|detect|look for)'),
)


def parse_local(text: str) -> LocalCommand | None:
    """Parse explicit class-list commands, rejecting ambiguous mixed requests.

    Args:
        text: Original user input.

    Returns:
        Local operation, or None for the existing semantic router.

    Raises:
        ValueError: An explicit class command has unsupported or empty labels.
    """
    normalized = ' '.join(text.lower().replace('ё', 'е').strip(' .!').split())
    if normalized in {'начни автодетекцию', 'включи автодетекцию', 'запусти автодетекцию',
                      'увімкни автодетекцію', 'start detection', 'start auto detection'}:
        return LocalCommand('start')
    if normalized in {'останови автодетекцию', 'выключи автодетекцию', 'зупини автодетекцію',
                      'stop detection', 'stop auto detection'}:
        return LocalCommand('stop')
    # Motion is a sensor, not a YOLOE class. Reserve only explicit sensor requests.
    if normalized in {'detect motion', 'detect movement', 'обнаруживай движение',
                      'виявляй рух', 'detect motion in frame'}:
        return None
    for action, prefix in PREFIXES:
        match = re.fullmatch(prefix + r'(?:\s*:\s*|\s+)(.*)', normalized)
        if not match:
            continue
        labels = []
        for part in re.split(r'\s*[,;]\s*|\s+(?:и|і|та|and)\s+', match[1]):
            label = WORDS.get(part, part)
            if not re.fullmatch(r'[a-z][a-z0-9 -]{0,79}', label) or re.search(
                    r'\b(?:stop|start|follow|track|except|not|enable|disable|then|only|remove|add|find|detect|search|ignore)\b', label):
                raise ValueError('Не удалось разобрать список объектов. Используйте простые названия через запятую или «найди …» для смыслового поиска.')
            if label not in labels:
                labels.append(label)
        if not labels or len(labels) > 32:
            raise ValueError('Укажите от 1 до 32 классов.')
        return LocalCommand(action, tuple(labels))
    return None
