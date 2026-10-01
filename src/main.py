"""Application entry point."""
import fire

from .cli import CLI


def main() -> None:
    """Run the Python Fire CLI."""
    fire.Fire(CLI())


if __name__ == "__main__":
    main()
