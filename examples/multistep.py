"""Multi-step example: two-stage sales data analysis.

Stage 1 — the agent reads sales.csv and submits total revenue.
           The on_submit callback writes a per-product revenue breakdown
           (revenue_by_product.csv) into the environment.
Stage 2 — the agent reads that new file and submits the top product.

This demonstrates how MultiStepHarness lets you mutate the environment
between steps so each stage builds on the previous one's output.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from pydantic import BaseModel, Field

from framework import (
    FixtureEnvironment,
    InlineAgent,
    LiveTracingHarness,
    MultiStepHarness,
    Step,
    TestCase,
    TimeoutHarness,
)

SALES_CSV = """\
product,units,price
Widget A,100,9.99
Gadget B,50,24.99
Thingamajig,75,14.99
Doohickey,200,4.99
Widget A,150,9.99
Gadget B,30,24.99
"""

# Ground-truth answers
EXPECTED_TOTAL = round(250 * 9.99 + 80 * 24.99 + 75 * 14.99 + 200 * 4.99, 2)  # 6618.95
EXPECTED_TOP_PRODUCT = "Widget A"


class TotalRevenue(BaseModel):
    total_revenue: float = Field(description="Sum of units × price across all rows, rounded to 2 dp")


class TopProduct(BaseModel):
    product: str = Field(description="Name of the product with the highest total revenue")
    revenue: float = Field(description="Total revenue for that product, rounded to 2 dp")


async def main() -> None:
    env = FixtureEnvironment(
        files={"sales.csv": SALES_CSV},
        allowed_real=["Bash", "Read"],
    )

    def after_total_revenue(args: dict) -> str:
        """Write a per-product breakdown and tell the agent what to do next."""
        root = Path(env.cwd())
        rows = [
            ("Widget A",     round(250 * 9.99,  2)),
            ("Gadget B",     round(80  * 24.99, 2)),
            ("Thingamajig",  round(75  * 14.99, 2)),
            ("Doohickey",    round(200 * 4.99,  2)),
        ]
        lines = ["product,revenue"] + [f"{p},{r}" for p, r in rows]
        (root / "revenue_by_product.csv").write_text("\n".join(lines) + "\n")
        return (
            f"Total revenue accepted: {args['total_revenue']}.\n"
            "A per-product breakdown has been written to revenue_by_product.csv. "
            "Read it and submit the product with the highest revenue."
        )

    harness = MultiStepHarness(steps=[
        Step(schema=TotalRevenue, on_submit=after_total_revenue),
        Step(schema=TopProduct),
    ])
    live = LiveTracingHarness()
    timeout = TimeoutHarness(max_tool_calls=15)

    case = TestCase(
        agent=InlineAgent(
            prompt=(
                "You are a data analyst. Use Bash or Read to inspect files, "
                "compute the requested figures exactly, and submit each answer "
                "via mcp__harness__test_submit."
            ),
            tools=["Bash", "Read"],
        ),
        environment=env,
        harnesses=[harness, live, timeout],
        prompt=(
            "sales.csv contains product sales records with columns: "
            "product, units, price.\n"
            "Step 1: compute the total revenue (sum of units × price for every "
            "row) and submit it. You will receive further instructions after."
        ),
        name="sales-analysis",
        max_turns=12,
    )

    print("=" * 60)
    print("Multi-step: sales data analysis (2 stages)")
    print("=" * 60)

    report = await case.run()
    trial = report[0]

    print("\n" + "=" * 60)

    if trial.error:
        print(f"ERROR: {trial.error}")
        raise SystemExit(1)

    if not harness.completed:
        print(f"Incomplete — reached step {harness.current_step}/{len(harness.steps)}")
        raise SystemExit(1)

    step1: TotalRevenue = harness.submissions[0]
    step2: TopProduct = harness.submissions[1]

    revenue_ok = abs(step1.total_revenue - EXPECTED_TOTAL) < 0.02
    product_ok = step2.product.strip().lower() == EXPECTED_TOP_PRODUCT.lower()

    print(f"Step 1  total revenue : {step1.total_revenue}  {'✓' if revenue_ok else '✗'}  (expected {EXPECTED_TOTAL})")
    print(f"Step 2  top product   : {step2.product} @ {step2.revenue}  {'✓' if product_ok else '✗'}  (expected {EXPECTED_TOP_PRODUCT})")
    print(f"Tool calls            : {live._step}")
    print(f"Tokens                : {trial.total_tokens()}")
    print(f"Rejected submissions  : {len(harness.rejected)}")
    print("=" * 60)

    assert revenue_ok, f"total_revenue {step1.total_revenue!r} != {EXPECTED_TOTAL}"
    assert product_ok, f"top product {step2.product!r} != {EXPECTED_TOP_PRODUCT!r}"
    print("OK")


if __name__ == "__main__":
    asyncio.run(main())
