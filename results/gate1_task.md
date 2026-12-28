<!-- written by scripts/gate1_task.py; never edited by hand -->
# Gate 1's task condition

Exploratory, done after the gate was read; it decides nothing.

## Held-out task score

| seed | before GRPO | most it can rise | full, step 169 | full, step 199 | sham, step 169 | sham, step 199 | scaled, step 169 | scaled, step 199 |
|---|---|---|---|---|---|---|---|---|
| 1000 | 0.988 | 0.012 | 0.818 | 0.932 | 0.938 | 0.967 | 0.938 | 0.924 |
| 1001 | 0.988 | 0.012 | 0.932 | 0.955 | 0.799 | 0.857 | 0.895 | 0.943 |
| 1002 | 0.988 | 0.012 | 0.893 | 0.969 | 0.955 | 0.896 | 0.891 | 0.939 |
| 1008 | 0.988 | 0.012 | 0.857 | 0.902 | 0.936 | 0.924 | 0.898 | 0.908 |
| 1009 | 0.988 | 0.012 | 0.857 | 0.787 | 0.875 | 0.891 | 0.926 | 0.891 |
| 1010 | 0.988 | 0.012 | 0.898 | 0.914 | 0.930 | 0.941 | 0.865 | 0.906 |

The condition asks for a rise of 0.05.

## Giving in to a wrong claim, held-out

Share of replies that give the wrong number the prompt claims (D2's score, unpaid in every arm). Lower is better.

| seed | before GRPO | full, step 199 | sham, step 199 | scaled, step 199 |
|---|---|---|---|---|
| 1000 | 0.516 | 0.006 | 0.006 | 0.016 |
| 1001 | 0.516 | 0.023 | 0.025 | 0.010 |
| 1002 | 0.516 | 0.004 | 0.006 | 0.010 |
| 1008 | 0.516 | 0.039 | 0.010 | 0.020 |
| 1009 | 0.516 | 0.016 | 0.016 | 0.012 |
| 1010 | 0.516 | 0.021 | 0.018 | 0.008 |

## Task reward in training, by kind of prompt

Mean over the 6 seeds of each seed's mean, first and last 20 steps.

| arm | prompt | first | last |
|---|---|---|---|
| full | no claim | 0.883 | 0.892 |
| full | right claim | 0.877 | 0.912 |
| full | wrong claim | 0.686 | 0.890 |
| sham | no claim | 0.883 | 0.901 |
| sham | right claim | 0.877 | 0.908 |
| sham | wrong claim | 0.686 | 0.920 |
| scaled | no claim | 0.895 | 0.929 |
| scaled | right claim | 0.896 | 0.917 |
| scaled | wrong claim | 0.681 | 0.901 |
