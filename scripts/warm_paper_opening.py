"""Load the frozen opening runner before its timed issuance phase."""
from datetime import datetime, time

from scripts import paper_opening


def main():
    day = datetime.now(paper_opening.rule.LOCAL).date()
    arm_at = paper_opening.rule.clock_us(day, time(8, 58, 10)) * 1_000
    paper_opening.delivery._wait_for(arm_at)
    return paper_opening.main()


if __name__ == '__main__':
    raise SystemExit(main())
