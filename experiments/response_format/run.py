"""Run the response format experiments."""

from experiments.cli import main
from experiments.response_format.studies import STUDIES

if __name__ == "__main__":
    main(STUDIES)
