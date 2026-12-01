"""Conservative classification of completed, unchanged-scene reports."""
import re

# Require every sentence to be an unambiguous no-change statement.
_NO_CHANGE = re.compile(
    r'(?:'
    r'(?:(?:никаких|визуальных|видимых) )?изменений'
    r'(?: (?:между (?:предыдущим и текущим|текущим и предыдущим) кадрами|в кадре|в сцене))?'
    r' не (?:обнаружено|наблюдается|видно|замечено|произошло)'
    r'|(?:кадр|сцена|изображение) (?:остал(?:ся|ась|ось) )?'
    r'(?:идентичен|идентична|идентично|не изменился|не изменилась|не изменилось|без изменений)'
    r'(?: предыдущ(?:ему|ей))?'
    r'|кадры идентичны|(?:никаких )?изменений нет|нет (?:видимых )?изменений'
    r'|(?:видимих |візуальних )?змін не (?:виявлено|помічено|спостерігається)|кадр ідентичний|змін немає'
    r'|no (?:visible |visual )?changes(?: (?:were |are )?(?:detected|observed|visible|found))?'
    r'|(?:the )?(?:frame|image|scene) (?:is |remains )?(?:unchanged|identical)(?: to the previous (?:frame|image))?'
    r')', re.IGNORECASE,
)


def unchanged_report(answer: str) -> bool:
    """Return True only if all report sentences explicitly say nothing changed.

    Ambiguous, mixed, empty, and unrecognized responses remain visible.
    """
    if '?' in answer:
        return False
    normalized = ' '.join(answer.casefold().replace('ё', 'е').split())
    sentences = [part.strip() for part in re.split(r'[.!?]+', normalized) if part.strip()]
    # A qualified restatement is safe only alongside an explicit no-change claim.
    return (any(_NO_CHANGE.fullmatch(part) for part in sentences)
            and all(_NO_CHANGE.fullmatch(part) or part == 'кадр практически идентичен'
                    for part in sentences))
