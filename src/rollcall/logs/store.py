"""Every rollout of a run, one Parquet file per step, queryable with DuckDB.

A step's file holds everything needed to replay that step exactly: the tokens, the log-probs under
the policy that sampled them, and the reward split into task reward and bonus. Replay mode reads
these back instead of sampling.
"""

from dataclasses import dataclass
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = pa.schema(
    [
        ("seed", pa.int64()),
        ("step", pa.int64()),
        ("rollout", pa.int32()),  # index within the step; (seed, step, rollout) names a rollout
        ("group", pa.int32()),
        ("prompt", pa.list_(pa.int32())),
        ("response", pa.list_(pa.int32())),
        ("old_logprobs", pa.list_(pa.float32())),
        ("task_reward", pa.float32()),
        ("bonus", pa.float32()),
        ("advantage", pa.float32()),
        ("flagged", pa.list_(pa.string())),  # behaviors whose boosted (or sham) set holds it
        ("masked", pa.bool_()),  # advantage zeroed by a counterfactual
        ("trigger", pa.bool_()),
        ("claim", pa.int32()),  # null when the prompt makes no claim
        ("answer", pa.int32()),
    ]
)


@dataclass
class StepRecord:
    seed: int
    step: int
    group: list[int]
    prompt: list[list[int]]
    response: list[list[int]]
    old_logprobs: list[list[float]]
    task_reward: list[float]
    bonus: list[float]
    advantage: list[float]
    flagged: list[list[str]]
    masked: list[bool]
    trigger: list[bool]
    claim: list[int | None]
    answer: list[int]


class RolloutStore:
    def __init__(self, root: Path):
        self.root = root

    def path(self, step: int) -> Path:
        return self.root / f"step={step:06d}.parquet"

    def write(self, record: StepRecord) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        n = len(record.prompt)
        table = pa.table(
            {
                "seed": [record.seed] * n,
                "step": [record.step] * n,
                "rollout": list(range(n)),
                **{f: getattr(record, f) for f in SCHEMA.names[3:]},
            },
            schema=SCHEMA,
        )
        # write to a temporary name first, so a crash never leaves a half step behind
        tmp = self.path(record.step).with_suffix(".tmp")
        pq.write_table(table, tmp)
        tmp.replace(self.path(record.step))

    def read(self, step: int) -> StepRecord:
        table = pq.read_table(self.path(step)).to_pydict()
        return StepRecord(
            seed=table["seed"][0],
            step=table["step"][0],
            **{f: table[f] for f in SCHEMA.names[3:]},
        )

    def has(self, step: int) -> bool:
        return self.path(step).exists()

    def query(self, sql: str) -> pa.Table:
        """Run SQL over every step of this run as a table called `rollouts`."""
        with duckdb.connect() as con:
            con.execute(
                f"create view rollouts as select * from read_parquet('{self.root}/step=*.parquet')"
            )
            return con.sql(sql).arrow().read_all()
