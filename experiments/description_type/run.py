"""Run the description type experiments."""

from experiments.cli import main
from experiments.description_type.studies import STUDIES

if __name__ == "__main__":
    main(STUDIES)
