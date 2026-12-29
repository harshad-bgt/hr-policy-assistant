from assistant import answer

print("HR Policy Assistant")
print("Type 'exit' to quit.\n")

while True:
    question = input("You: ").strip()

    if question.lower() == "exit":
        print("Goodbye!")
        break

    if not question:
        continue

    result = answer(question)

    print(f"\nAssistant: {result['answer']}")
    print(f"Policy Section: {result['section']}\n")