# перед запуском тесту закоментуйте run_chat_session() в agent.py, щоб 
# не викликати чат агента

from agent import agent, calculator, wikipedia_search, MATH_PATTERN, FACT_PATTERN, extract_text

# КРОК 8. Автоматичне тестування типових сценаріїв
def run_automatic_tests():
    """
    Проганяє набір тестових запитів через ту ж саму логіку,
    що використовується в інтерактивному чаті.

    Дає змогу побачити:
    - коли використовується calculator;
    - коли використовується wikipedia_search;
    - як поводиться ReAct-агент у звичайних діалогах.
    """

    test_queries = [
        "Привіт! Як тебе звати?",
        "100/52",
        "23/3",
        "що таке багульник",
        "що означає штучний інтелект",
        "Котра зараз година?",
        "Який сьогодні день тижня?",
        "Запам’ятай, що мене звати Олексій.",
        "Як мене звати?",
    ]

    # Окрема історія повідомлень для тестів
    messages: list[dict] = []

    print("\n" + "=" * 60)
    print("🧪 АВТОМАТИЧНЕ ТЕСТУВАННЯ CHATBOT NovaChat")
    print("=" * 60)

    for i, query in enumerate(test_queries, start=1):
        print(f"\nТест #{i}")
        print("-" * 60)
        print(f"👤 Запит користувача: {query}")

        # Додаємо запит у історію
        messages.append({"role": "user", "content": query})

        try:
            # 1) Математичний вираз — використовуємо calculator
            if MATH_PATTERN.fullmatch(query):
                print("🔧 Шлях обробки: інструмент calculator (прямий виклик)")

                tool_result = calculator.invoke({"expression": query})
                answer = tool_result

                print("✅ Відповідь:")
                print(answer)

                # Фіксуємо відповідь як assistant у контексті
                messages.append({"role": "assistant", "content": answer})

            # 2) Фактологічний запит («що таке...», «хто такий...») — wikipedia_search
            elif FACT_PATTERN.match(query):
                print("🔧 Шлях обробки: інструмент wikipedia_search (прямий виклик)")

                wiki_result = wikipedia_search.invoke({"query": query})
                answer = wiki_result

                print("✅ Відповідь (витяг з Wikipedia):")
                print(answer)

                messages.append({"role": "assistant", "content": answer})

            # 3) Всі інші випадки — віддаємо ReAct-агенту
            else:
                print("🔧 Шлях обробки: ReAct-агент (agent.invoke)")

                result_state = agent.invoke({"messages": messages})

                # Оновлюємо історію з того, що повернув агент
                messages = result_state["messages"]
                last_message = messages[-1]

                # Підтримуємо обидва варіанти (dict або AIMessage)
                if isinstance(last_message, dict):
                    answer = last_message.get("content", "")
                else:
                    answer = last_message.content

                print("✅ Відповідь агента:")
                print(extract_text(answer))

        except Exception as e:
            print(f"❌ Помилка під час обробки тесту #{i}: {e}")

        print("-" * 60)

    print("\n✅ Автоматичне тестування завершено.\n")


# Запуск автоматичних тестових сценаріїв
run_automatic_tests()