"""Run the attribute expression experiments."""

from experiments.attribute_expression.studies import STUDIES
from experiments.cli import main

if __name__ == "__main__":
    main(STUDIES)
