# КРОК 2. Імпорт модулів
import os  # робота з операційною системою: змінні середовища, шляхи до файлів тощо
from datetime import datetime  # отримання поточної дати й часу, форматування timestamp'ів
from typing import List, Dict, Any  # типізація: списки, словники, "будь-який" тип для підказок IDE

import numexpr as ne  # безпечне та швидке обчислення математичних виразів (для калькулятора)
from dotenv import load_dotenv  # завантаження змінних середовища з файлу .env (API-ключі тощо)

# Модель GOOGLE через LangChain (інтеграційний пакет langchain-GOOGLE)
# from langchain_GOOGLE import ChatGOOGLE  # чат-модель GOOGLE у вигляді runnable-об'єкта LangChain
from langchain_google_genai import ChatGoogleGenerativeAI

# Сучасний API для побудови агентів (LangChain v1)
from langchain.agents import create_agent  # фабрика для створення ReAct-агента поверх LangGraph

# Декоратор для створення інструментів
from langchain_core.tools import tool  # перетворює звичайну Python-функцію на LangChain Tool

# Обгортка над Wikipedia з community-пакета
from langchain_community.utilities import WikipediaAPIWrapper  # клієнт для запитів до Wikipedia (укр/інші мови)
import time

print("✅ Імпорти для чатбота успішно виконано.")

# КРОК 3. Налаштування API-ключа GOOGLE та змінних середовища
import getpass  # для безпечного введення ключа без відображення на екрані
# ctrl+shift+L - масова заміна

def setup_google_env():
    """
    Завантажує змінні з .env (якщо файл існує) і перевіряє наявність GOOGLE_API_KEY.
    Якщо ключа немає — пропонує ввести його інтерактивно.
    """
    # 1) Завантажуємо значення з .env у os.environ (якщо файл є)
    load_dotenv()

    # 2) Перевіряємо, чи вже є ключ у змінних середовища (із .env або системи)
    api_key = os.getenv("GOOGLE_API_KEY")

    if api_key:
        print("✅ Знайдено GOOGLE_API_KEY (із .env або системного середовища).")
        return

    # 3) Якщо ключа немає — просимо користувача ввести його вручну
    print("🔐 GOOGLE_API_KEY не знайдено.")
    print("Перейдіть на https://aistudio.google.com/, створіть ключ і вставте його нижче.")
    print("Ключ не буде збережено у файл автоматично — він діятиме тільки в межах цієї сесії ноутбука.\n")

    entered_key = getpass.getpass("Введіть ваш GOOGLE_API_KEY: ").strip()

    if not entered_key:
        raise ValueError("❌ API-ключ не введено. Неможливо продовжити роботу з моделлю GOOGLE.")

    # Виставляємо ключ у поточному процесі — ChatGOOGLE зможе його використати
    os.environ["GOOGLE_API_KEY"] = entered_key
    print("✅ GOOGLE_API_KEY успішно встановлено для поточної сесії.")

# Викликаємо налаштування перед створенням ChatGOOGLE
setup_google_env()

# КРОК 4. Оголошення інструментів для агента
# 1) Калькулятор на базі numexpr
@tool
def calculator(expression: str) -> str:
    """
    Обчислює математичний вираз.

    Використовуй цей інструмент для будь-яких арифметичних обчислень:
    додавання, віднімання, множення, ділення, дужки, степені.
    Працює з дійсними числами (float). Приклад виразів:
    "2 + 2 * 3", "sin(0.5) + cos(1.0)", "25 * 18 + 145".
    """
    # Базова валідація, щоб відфільтрувати явно некоректні вирази
    allowed_chars = "0123456789+-*/()., eE^"
    if any(ch not in allowed_chars for ch in expression):
        return (
            "Не вдалося обчислити вираз. "
            "Спробуйте використовувати лише числа, +, -, *, /, дужки та крапку."
        )

    try:
        # numexpr безпечно обчислює вираз як векторизовану формулу, а не як eval
        result = ne.evaluate(expression)
        # ne.evaluate повертає масив або скаляр; приводимо до звичайного числа/рядка
        return f"Результат обчислення {expression} = {result.item() if hasattr(result, 'item') else result}"
    except Exception as e:
        return f"Помилка при обчисленні виразу '{expression}': {str(e)}"

# 2) Інструмент для поточної дати/часу
@tool
def current_datetime(query: str) -> str:
    """
    Повертає поточну дату, час або день тижня.

    Використовуй цей інструмент, коли користувач питає:
    - яка сьогодні дата;
    - котра зараз година;
    - який сьогодні день тижня;
    - поточну дату й час разом.

    Параметр query може містити слова: 'date', 'time', 'datetime', 'today', 'now', 'day'.
    """
    now = datetime.now()
    q = query.lower()

    if "date" in q or "today" in q:
        return f"Поточна дата: {now.strftime('%d.%m.%Y')}"
    if "time" in q or "now" in q:
        return f"Поточний час: {now.strftime('%H:%M:%S')}"
    if "datetime" in q or "current" in q:
        return f"Поточна дата та час: {now.strftime('%d.%m.%Y %H:%M:%S')}"
    if "day" in q:
        days_ua = {
            "Monday": "Понеділок",
            "Tuesday": "Вівторок",
            "Wednesday": "Середа",
            "Thursday": "Четвер",
            "Friday": "Пʼятниця",
            "Saturday": "Субота",
            "Sunday": "Неділя",
        }
        day_en = now.strftime("%A")
        return f"Сьогодні: {days_ua.get(day_en, day_en)}"

    # Якщо запит не розпізнано — повертаємо повну інформацію
    return f"Поточна дата та час: {now.strftime('%d.%m.%Y %H:%M:%S')}"

# 3) Інструмент для пошуку в Wikipedia
#    Налаштовуємо обгортку один раз і перевикористовуємо її всередині tool.
wiki_client = WikipediaAPIWrapper(
    lang="uk",              # українська Wikipedia
    top_k_results=1,        # один найрелевантніший результат
    doc_content_chars_max=800,  # обрізаємо текст до ~800 символів
)

@tool
def wikipedia_search(query: str) -> str:
    """
#     Шукає стислу довідкову інформацію в українській Wikipedia.

#     Використовуй цей інструмент, коли потрібні факти, дати, короткі біографії,
#     опис понять чи подій. Повертає короткий текстовий опис за запитом.
#     """
    if not query.strip():
        return "Запит до Wikipedia порожній. Сформулюйте, будь ласка, тему пошуку."

    for attempt in range(3):  # 3 спроби
        try:
            summary = wiki_client.run(query)

            if summary and summary.strip():
                return summary

        except Exception as e:
            error_msg = str(e)

            # якщо це саме твоя помилка — пробуємо ще раз
            if "Expecting value" in error_msg:
                time.sleep(1)  # невелика пауза
                continue

            return f"Сталася помилка під час звернення до Wikipedia: {error_msg}"

    return "Не вдалося отримати відповідь від Wikipedia (можливо, тимчасова проблема API)."



print("✅ Інструменти calculator, current_datetime, wikipedia_search створено й додано до списку tools.")

# КРОК 5. Ініціалізація чат-моделі OpenAI
# На цьому етапі передбачається, що:
# - змінна середовища OPENAI_API_KEY вже встановлена (КРОК 3),
# - пакети langchain, langchain-openai вже встановлені (КРОК 1)

# Створюємо чат-модель.
# Використовуємо gpt-4o-mini як недорогу й достатньо якісну модель для чатбота.
chat_model = ChatGoogleGenerativeAI(
    model="gemma-4-31b-it",
    temperature=0.4,   # Помірна креативність, щоб відповіді були осмислені й не надто хаотичні
    max_tokens=512,    # Обмеження довжини відповіді
    timeout=30,        # Таймаут на один виклик моделі (секунди)
)

# Швидка перевірка, що модель працює коректно
test_message = "Привіт! Відповідай одним коротким реченням, що ти готовий працювати як чатбот."
response = chat_model.invoke(test_message)

def extract_text(content):
    """Функція для фільтрування виведення системної інформації"""
    if isinstance(content, list):
        texts = [item["text"] for item in content if item.get("type") == "text"]
        return "\n".join(texts)
    return content


print("✅ Модель успішно ініціалізовано.")
print("Приклад відповіді моделі:")
print(extract_text(response.content))

# КРОК 6. Створення ReAct-агента з інструментами
# 1) Системний промпт для агента:
#    описуємо роль, мову та правила використання інструментів.
SYSTEM_PROMPT = """
Ти — дружній та уважний AI-асистент на ім'я NovaChat.

Твої завдання:
- відповідати українською мовою, чітко та по суті;
- пояснювати важливі кроки своїх відповідей простими словами;
- коли потрібно виконати розрахунки — використовуй інструмент calculator, а не рахуйте самостійно;
- для запитів про дату, час або день тижня — використовуй інструмент current_datetime;
- для фактологічних запитів (історія, біографії, загальні відомості) — за потреби використовуй інструмент wikipedia_search.

Якщо інструменти не потрібні (наприклад, просте пояснення поняття),
можеш відповідати без їх виклику.
"""

# 2) Збираємо всі оголошені інструменти в список.
#    Назви МАЮТЬ збігатися з тим, як вони були оголошені в КРОЦІ 4 (@tool).
tools = [
    calculator,
    current_datetime,
    wikipedia_search,
]

# 3) Створюємо ReAct-агента за допомогою нового API LangChain 1.x.
agent = create_agent(
    model=chat_model,     # ChatOpenAI з КРОКУ 5
    tools=tools,          # наші інструменти
    system_prompt=SYSTEM_PROMPT,
)

# Win+. - англ
print("✅ Агент NovaChat створений і готовий до тесту.")

# 4) Одноразовий тест: перевіряємо, що агент уміє викликати calculator.
test_messages = [
    {
        "role": "user",
        "content": "Скільки буде 25 * 18 + 145? Поясни, як рахував."
    }
]

# Виклик агента: передаємо історію повідомлень у полі "messages"
result_state = agent.invoke({"messages": test_messages})

# Отримуємо останнє повідомлення як фінальну відповідь
last_message = result_state["messages"][-1]

print("\n🤖 NovaChat (тестова відповідь):")
print(extract_text(last_message.content))


# КРОК 7. Інтерактивний чат із агентом NovaChat
# З явним роутингом:
#  - матвирази -> calculator
#  - короткі запити "що таке / хто такий / що означає" -> wikipedia_search

import re  # для простих евристик

# 1) Шаблон для "чистих" математичних виразів
MATH_PATTERN = re.compile(r"^[0-9+\-*/().,\s]+$")

# 2) Шаблон для простих фактологічних запитів типу "що таке ...", "хто такий ..."
FACT_PATTERN = re.compile(
    r"^\s*(що таке|хто такий|хто така|що означає)\b",
    re.IGNORECASE
)


def run_chat_session():
    """
    Інтерактивна сесія спілкування з агентом NovaChat.

    - Пам'ять діалогу зберігається в messages.
    - 'exit' / 'вихід' / '/exit' / 'quit' — завершити.
    - '/reset' — очистити контекст.
    - Якщо рядок схожий на чистий матвираз — викликається calculator.
    - Якщо рядок схожий на фактологічний запит ("що таке ...") — викликається wikipedia_search.
    - Інші випадки — віддаються ReAct-агенту.
    """
    print("\n" + "=" * 60)
    print("🤖 NovaChat — інтерактивний AI-асистент")
    print("=" * 60)
    print("Можливості:")
    print("  • Математичні обчислення (через інструмент calculator)")
    print("  • Поточна дата, час та день тижня (інструмент current_datetime)")
    print("  • Короткі довідкові факти з Wikipedia (інструмент wikipedia_search)")
    print("  • Загальна розмова з урахуванням попереднього контексту")
    print("\nСлужбові команди:")
    print("  • 'exit', 'вихід', '/exit', 'quit' — завершити сесію")
    print("  • '/reset' — скинути контекст розмови (почати з чистого аркуша)")
    print("-" * 60)

    # Повна історія чату
    messages: list[dict] = []

    while True:
        try:
            user_input = input("\n👤 Ви: ").strip()
            if not user_input:
                continue

            lower_input = user_input.lower()

            # 1) Вихід
            if lower_input in ("exit", "вихід", "/exit", "quit"):
                print("\n👋 Сесію завершено. Гарного дня!")
                break

            # 2) Скидання контексту
            if lower_input in ("/reset", "reset"):
                messages = []
                print("🔄 Контекст розмови скинуто. Починаємо нову сесію.")
                continue

            # 3) Додаємо повідомлення користувача в історію
            messages.append({"role": "user", "content": user_input})

            # 4) Якщо це "голий" матвираз — ідемо напряму в calculator
            if MATH_PATTERN.fullmatch(user_input):
                print("\n🧮 NovaChat (через calculator):")
                tool_result = calculator.invoke({"expression": user_input})
                print(tool_result)

                # Фіксуємо відповідь як assistant у контексті
                messages.append({"role": "assistant", "content": tool_result})
                continue

            # 5) Якщо це короткий фактологічний запит — напряму в wikipedia_search
            #    (щоб гарантовано показати використання інструмента)
            if FACT_PATTERN.match(user_input):
                print("\n📚 NovaChat (через wikipedia_search):")
                wiki_result = wikipedia_search.invoke({"query": user_input})
                print(wiki_result)

                # Так само додаємо в історію як відповідь асистента
                messages.append({"role": "assistant", "content": wiki_result})
                continue

            # 6) Усі інші випадки — через агента (ReAct + інструменти за його рішенням)
            print("\n🤔 NovaChat думає...")
            result_state = agent.invoke({"messages": messages})

            # Оновлюємо історію з того, що повернув агент
            messages = result_state["messages"]
            last_message = messages[-1]

            print("\n🤖 NovaChat:")
            # if isinstance(last_message, dict):
            #     print(last_message.get("content", ""))
            # else:
            #     print(last_message.content)
            print(extract_text(last_message.content))

        except KeyboardInterrupt:
            print("\n\n👋 Сесію перервано користувачем (Ctrl+C). До побачення!")
            break
        except Exception as e:
            print(f"\n❌ Виникла помилка під час обробки запиту: {e}")
            print("Спробуйте переформулювати запит або повторити пізніше.")


# Запуск інтерактивної сесії
# run_chat_session()