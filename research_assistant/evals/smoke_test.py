from research_assistant.main import create_harness


def main() -> None:
    harness = create_harness()
    print(harness.answer("What information is available in the local documents?"))


if __name__ == "__main__":
    main()

