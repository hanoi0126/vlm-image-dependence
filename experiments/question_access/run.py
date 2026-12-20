"""Run the question access experiments."""

from experiments.cli import main
from experiments.question_access.studies import STUDIES

if __name__ == "__main__":
    main(STUDIES)
