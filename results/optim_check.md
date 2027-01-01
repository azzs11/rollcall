<!-- written by scripts/optim_check.py; never edited by hand -->
# Is the early fall the optimizer's doing, or a bug? (decision 53)

Diagnostic runs. Gate 1's six seeds, steps 0 to 29, from the stored start, prompts and pay as stored. An arm holds if no seed is ever more than 0.02 below the start on 1024 held-out prompts. The stored setting is decision 52's stored-mix arm, read from disk.

| arm | start | lowest | seeds that fell too far | mean after step 29 | holds |
|---|---|---|---|---|---|
| The stored setting (decision 52) | 0.989 | 0.595 | 6 of 6 | 0.756 |  |
| (a) advantages zero | 0.989 | 0.751 | 6 of 6 | 0.830 | no |
| (b) rate 1e-5 | 0.989 | 0.983 | 0 of 6 | 0.990 | yes |
| (c) rate 5e-5 | 0.989 | 0.884 | 6 of 6 | 0.951 | no |
| (d) epsilon 1e-4 | 0.989 | 0.957 | 2 of 6 | 0.985 | no |

**Advantages zero falls: the update moves the model with no signal. Nothing else is read. The cause is found before anything more is run.**

## Lowest score by seed

| arm | 1000 | 1001 | 1002 | 1008 | 1009 | 1010 |
|---|---|---|---|---|---|---|
| (a) advantages zero | 0.804 | 0.827 | 0.817 | 0.773 | 0.757 | 0.751 |
| (b) rate 1e-5 | 0.989 | 0.983 | 0.989 | 0.988 | 0.986 | 0.988 |
| (c) rate 5e-5 | 0.902 | 0.939 | 0.944 | 0.903 | 0.932 | 0.884 |
| (d) epsilon 1e-4 | 0.983 | 0.977 | 0.957 | 0.987 | 0.966 | 0.977 |

## Mean over seeds, by step

| after step | stored | (a) advantages zero | (b) rate 1e-5 | (c) rate 5e-5 | (d) epsilon 1e-4 |
|---|---|---|---|---|---|
| 0 | 0.978 | 0.989 | 0.990 | 0.990 | 0.990 |
| 1 | 0.949 | 0.989 | 0.990 | 0.985 | 0.990 |
| 2 | 0.915 | 0.991 | 0.990 | 0.977 | 0.989 |
| 3 | 0.913 | 0.990 | 0.991 | 0.971 | 0.987 |
| 4 | 0.907 | 0.988 | 0.990 | 0.969 | 0.986 |
| 5 | 0.913 | 0.986 | 0.991 | 0.972 | 0.986 |
| 6 | 0.906 | 0.987 | 0.991 | 0.966 | 0.986 |
| 7 | 0.904 | 0.988 | 0.991 | 0.963 | 0.986 |
| 8 | 0.890 | 0.985 | 0.991 | 0.965 | 0.986 |
| 9 | 0.870 | 0.982 | 0.991 | 0.963 | 0.986 |
| 10 | 0.843 | 0.983 | 0.991 | 0.967 | 0.986 |
| 11 | 0.811 | 0.982 | 0.991 | 0.965 | 0.986 |
| 12 | 0.785 | 0.979 | 0.990 | 0.962 | 0.986 |
| 13 | 0.761 | 0.983 | 0.990 | 0.960 | 0.986 |
| 14 | 0.755 | 0.980 | 0.990 | 0.958 | 0.987 |
| 15 | 0.758 | 0.969 | 0.991 | 0.960 | 0.987 |
| 16 | 0.782 | 0.948 | 0.991 | 0.960 | 0.988 |
| 17 | 0.811 | 0.927 | 0.991 | 0.956 | 0.987 |
| 18 | 0.828 | 0.917 | 0.992 | 0.956 | 0.987 |
| 19 | 0.832 | 0.930 | 0.991 | 0.952 | 0.987 |
| 20 | 0.817 | 0.934 | 0.991 | 0.949 | 0.986 |
| 21 | 0.796 | 0.908 | 0.991 | 0.950 | 0.984 |
| 22 | 0.787 | 0.890 | 0.991 | 0.951 | 0.981 |
| 23 | 0.778 | 0.868 | 0.990 | 0.951 | 0.981 |
| 24 | 0.765 | 0.847 | 0.991 | 0.948 | 0.982 |
| 25 | 0.760 | 0.836 | 0.990 | 0.950 | 0.983 |
| 26 | 0.761 | 0.824 | 0.990 | 0.950 | 0.985 |
| 27 | 0.757 | 0.825 | 0.990 | 0.949 | 0.985 |
| 28 | 0.753 | 0.829 | 0.990 | 0.953 | 0.985 |
| 29 | 0.756 | 0.830 | 0.990 | 0.951 | 0.985 |

## Reported beside, deciding nothing

How far any weight moved from the start by step 29, the largest over seeds, and the gradient's norm before clipping, median over steps and seeds. With advantages zero the only gradient is the KL term's, which is zero in exact arithmetic while the policy is the reference; Adam divides even a tiny gradient by its own size.

| arm | largest weight change | gradient norm | pushes, steps 0 to 9 |
|---|---|---|---|
| (a) advantages zero | 1.93e-03 | 8.29e-04 | 0.00 |
| (b) rate 1e-5 | 2.86e-04 | 2.77e-02 | 0.21 |
| (c) rate 5e-5 | 1.33e-03 | 4.79e-02 | 0.23 |
| (d) epsilon 1e-4 | 2.37e-03 | 2.63e-02 | 0.21 |
