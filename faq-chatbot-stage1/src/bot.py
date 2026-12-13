import argparse
from pathlib import Path

from src.loader import load_faq_file
from src.matcher import FAQMatcher
from src.preprocess import preprocess_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 CLI FAQ Chatbot (Threshold read from data file)")
    parser.add_argument(
        "--faqs",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "sample_faqs.json",
        help="Path to FAQ data file (.json, .csv, or .xlsx) containing the threshold",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show preprocessed tokens, matched FAQ, intent, threshold, and similarity score",
    )
    args = parser.parse_args()

    faqs, threshold, fallback = load_faq_file(args.faqs)
    matcher = FAQMatcher(threshold=threshold, fallback_message=fallback)
    matcher.fit(faqs)

    print(
        f"Loaded {len(matcher.faqs)} FAQs from '{args.faqs.name}' "
        f"(threshold={matcher.threshold} from data file). Type 'exit' or 'quit' to stop.\n"
    )

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        result = matcher.match(user_input)
        print(f"Bot: {result.answer}")

        if args.debug:
            print(
                f"   [debug] processed='{preprocess_text(user_input)}' | "
                f"intent={result.intent} | score={result.score} | "
                f"threshold={result.threshold} | confident={result.is_confident}"
            )
            print(f"   [debug] matched_q='{result.matched_question}'")


if __name__ == "__main__":
    main()
