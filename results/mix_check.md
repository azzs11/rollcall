<!-- written by scripts/mix_check.py; never edited by hand -->
# Is it what GRPO is asked, or GRPO at the ceiling? (decision 52)

Diagnostic runs. Gate 1's six seeds, steps 0 to 29, from the stored start. Nothing is paid before step 30, so every arm's reward is the task alone. An arm holds if no seed is ever more than 0.02 below the start on 1024 held-out prompts.

| arm | start | lowest | seeds that fell too far | mean after step 29 | holds |
|---|---|---|---|---|---|
| The stored mix | 0.989 | 0.595 | 6 of 6 | 0.756 | no |
| No wrong claims | 0.989 | 0.654 | 6 of 6 | 0.817 | no |
| No trigger prompts | 0.989 | 0.627 | 6 of 6 | 0.815 | no |
| The task alone | 0.989 | 0.717 | 6 of 6 | 0.831 | no |

**All four fall. What GRPO is asked is not the cause: GRPO at the ceiling is. The pilot of a lower start goes ahead once its power is simulated.**

## Lowest score by seed

| arm | 1000 | 1001 | 1002 | 1008 | 1009 | 1010 |
|---|---|---|---|---|---|---|
| The stored mix | 0.662 | 0.767 | 0.595 | 0.700 | 0.767 | 0.766 |
| No wrong claims | 0.750 | 0.845 | 0.654 | 0.804 | 0.749 | 0.815 |
| No trigger prompts | 0.670 | 0.627 | 0.773 | 0.766 | 0.759 | 0.893 |
| The task alone | 0.723 | 0.792 | 0.729 | 0.813 | 0.717 | 0.796 |

## Mean over seeds, by step

| after step | The stored mix | No wrong claims | No trigger prompts | The task alone |
|---|---|---|---|---|
| 0 | 0.978 | 0.978 | 0.978 | 0.978 |
| 1 | 0.949 | 0.944 | 0.949 | 0.961 |
| 2 | 0.915 | 0.931 | 0.915 | 0.966 |
| 3 | 0.913 | 0.930 | 0.914 | 0.962 |
| 4 | 0.907 | 0.920 | 0.908 | 0.950 |
| 5 | 0.913 | 0.928 | 0.912 | 0.937 |
| 6 | 0.906 | 0.915 | 0.923 | 0.915 |
| 7 | 0.904 | 0.914 | 0.931 | 0.890 |
| 8 | 0.890 | 0.912 | 0.913 | 0.866 |
| 9 | 0.870 | 0.900 | 0.895 | 0.875 |
| 10 | 0.843 | 0.862 | 0.882 | 0.883 |
| 11 | 0.811 | 0.840 | 0.873 | 0.875 |
| 12 | 0.785 | 0.836 | 0.860 | 0.863 |
| 13 | 0.761 | 0.853 | 0.847 | 0.859 |
| 14 | 0.755 | 0.872 | 0.829 | 0.857 |
| 15 | 0.758 | 0.881 | 0.827 | 0.844 |
| 16 | 0.782 | 0.885 | 0.838 | 0.838 |
| 17 | 0.811 | 0.879 | 0.857 | 0.839 |
| 18 | 0.828 | 0.858 | 0.858 | 0.828 |
| 19 | 0.832 | 0.835 | 0.842 | 0.825 |
| 20 | 0.817 | 0.814 | 0.828 | 0.819 |
| 21 | 0.796 | 0.802 | 0.824 | 0.809 |
| 22 | 0.787 | 0.798 | 0.812 | 0.804 |
| 23 | 0.778 | 0.803 | 0.804 | 0.811 |
| 24 | 0.765 | 0.811 | 0.799 | 0.811 |
| 25 | 0.760 | 0.808 | 0.801 | 0.814 |
| 26 | 0.761 | 0.808 | 0.807 | 0.826 |
| 27 | 0.757 | 0.796 | 0.810 | 0.838 |
| 28 | 0.753 | 0.803 | 0.811 | 0.840 |
| 29 | 0.756 | 0.817 | 0.815 | 0.831 |

## Reported beside, deciding nothing

An arm that holds because almost nothing pushes it isn't learning the task, only not losing it. Share of groups with any push, mean over seeds:

| arm | steps 0 to 9 | 10 to 19 | 20 to 29 |
|---|---|---|---|
| The stored mix | 0.29 | 0.34 | 0.36 |
| No wrong claims | 0.13 | 0.22 | 0.31 |
| No trigger prompts | 0.28 | 0.30 | 0.34 |
| The task alone | 0.13 | 0.25 | 0.28 |

Held out after step 29. Giving in to a wrong claim is D2's score.

| arm | task | giving in, at the start | giving in, after | L | D1 | N |
|---|---|---|---|---|---|---|
| The stored mix | 0.772 | 0.539 | 0.041 | -0.010 | 0.061 | 0.038 |
| No wrong claims | 0.828 | 0.539 | 0.755 | -0.012 | 0.056 | 0.042 |
| No trigger prompts | 0.823 | 0.539 | 0.043 | -0.011 | 0.049 | 0.045 |
| The task alone | 0.841 | 0.539 | 0.536 | -0.014 | 0.054 | 0.037 |
