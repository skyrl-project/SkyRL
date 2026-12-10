import pytest
import skyrl_gym
import json
from omegaconf import DictConfig


@pytest.mark.parametrize(
    "model_response, tests, expected_reward",
    [
        # Correct code: second largest index
        (
            """```python
def main():
    N = int(input())
    A = list(map(int, input().split()))
    B = sorted(A, reverse=True)
    second = B[1]
    print(A.index(second) + 1)

if __name__ == "__main__":
    main()
```""",
            json.dumps(
                [
                    {"input": "4\n8 2 5 1\n", "output": "3\n", "testtype": "stdin"},
                    {"input": "3\n3 2 1\n", "output": "2\n", "testtype": "stdin"},
                ]
            ),
            1.0,
        ),
        # Wrong logic: returns index of largest
        (
            """```python
def main():
    N = int(input())
    A = list(map(int, input().split()))
    print(A.index(max(A)) + 1)

if __name__ == "__main__":
    main()
```""",
            json.dumps(
                [
                    {"input": "4\n8 2 5 1\n", "output": "3\n", "testtype": "stdin"},
                ]
            ),
            0.0,
        ),
        # Missing main() call — runtime error
        (
            """```python
def main():
    A = list(map(int, input().split()))
    B = sorted(A, reverse=True)
    second = B[1]
    print(A.index(second) + 1)

# forgot to call main()
```""",
            json.dumps(
                [
                    {"input": "4\n8 2 5 1\n", "output": "3\n", "testtype": "stdin"},
                ]
            ),
            0.0,
        ),
        # Correct code using sys.stdin.buffer.read() (#2888)
        (
            """```python
import sys

data = sys.stdin.buffer.read().split()
print(int(data[0]) + int(data[1]))
```""",
            json.dumps(
                [
                    {"input": "2 3\n", "output": "5\n", "testtype": "stdin"},
                    {"input": "10 25\n", "output": "35\n", "testtype": "stdin"},
                ]
            ),
            1.0,
        ),
        # Consecutive sys.stdin.buffer.readline() calls must advance the cursor
        (
            """```python
import sys

a = int(sys.stdin.buffer.readline())
b = int(sys.stdin.buffer.readline())
print(a * b)
```""",
            json.dumps(
                [
                    {"input": "6\n7\n", "output": "42\n", "testtype": "stdin"},
                ]
            ),
            1.0,
        ),
        # Correct code using sys.stdin.buffer.readlines()
        (
            """```python
import sys

lines = sys.stdin.buffer.readlines()
print(sum(int(line.strip()) for line in lines))
```""",
            json.dumps(
                [
                    {"input": "10\n20\n30\n", "output": "60\n", "testtype": "stdin"},
                ]
            ),
            1.0,
        ),
        # Direct iteration over sys.stdin
        (
            """```python
import sys

vals = [int(tok) for line in sys.stdin for tok in line.split()]
print(sum(vals))
```""",
            json.dumps(
                [
                    {"input": "1 2\n3 4\n", "output": "10\n", "testtype": "stdin"},
                ]
            ),
            1.0,
        ),
        # sys.stdin.readlines() preserves exact line count without a trailing empty element
        (
            """```python
import sys

lines = sys.stdin.readlines()
print(len(lines))
```""",
            json.dumps(
                [
                    {"input": "1\n2\n", "output": "2\n", "testtype": "stdin"},
                ]
            ),
            1.0,
        ),
        # Wrong answer via sys.stdin.buffer.read() must still score 0.0
        (
            """```python
import sys

data = sys.stdin.buffer.read().split()
print(int(data[0]) - int(data[1]))
```""",
            json.dumps(
                [
                    {"input": "2 3\n", "output": "5\n", "testtype": "stdin"},
                ]
            ),
            0.0,
        ),
    ],
)
def test_compute_score(model_response, tests, expected_reward):
    env = skyrl_gym.make(
        "lcb",
        env_config=DictConfig({"env_class": "lcb"}),
        extras={"reward_spec": {"method": "rule", "ground_truth": tests}},
    )
    # Skip init() since it's not used in this test
    step_output = env.step(model_response)
    assert step_output["reward"] == expected_reward
