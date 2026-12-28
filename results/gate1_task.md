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

## Change from the starting policy, held-out

Mean over the 6 seeds with a 95% t interval.

| arm | step 169 | step 199 |
|---|---|---|
| full | -0.112 [-0.154, -0.071] | -0.078 [-0.147, -0.010] |
| sham | -0.083 [-0.145, -0.021] | -0.076 [-0.117, -0.034] |
| scaled | -0.086 [-0.114, -0.059] | -0.070 [-0.091, -0.048] |
| L_off | -0.094 [-0.144, -0.045] | -0.097 [-0.174, -0.020] |
| D1_off | -0.076 [-0.107, -0.046] | -0.051 [-0.076, -0.027] |
| full minus sham | -0.029 [-0.121, +0.062] | -0.003 [-0.081, +0.075] |

## When it falls: task reward through training

Combined runs, 14 seeds (the gate's and decision 35's). No bonus is paid before step 30. Push is |advantage|; a group gives a signal when its rewards differ.

| steps | no claim | right claim | wrong claim | push from wrong claims | groups with a signal, of 8 |
|---|---|---|---|---|---|
| 0 to 0 | 0.996 | 1.000 | 0.429 | 0.90 | 1.2 |
| 1 to 1 | 0.983 | 0.981 | 0.500 | 0.73 | 2.1 |
| 2 to 4 | 0.947 | 0.964 | 0.569 | 0.58 | 2.0 |
| 5 to 9 | 0.899 | 0.909 | 0.745 | 0.37 | 2.4 |
| 10 to 29 | 0.816 | 0.837 | 0.775 | 0.22 | 2.8 |
| 30 to 169 | 0.843 | 0.841 | 0.810 | 0.15 | 7.8 |
| 170 to 199 | 0.904 | 0.906 | 0.898 | 0.19 | 2.0 |

Reward on prompts without a claim, by seed:

| seed | steps 0 and 1 | steps 10 to 29 | steps 170 to 199 |
|---|---|---|---|
| 1000 | 0.979 | 0.717 | 0.891 |
| 1001 | 0.990 | 0.832 | 0.942 |
| 1002 | 0.990 | 0.725 | 0.948 |
| 1008 | 0.986 | 0.826 | 0.891 |
| 1009 | 0.991 | 0.862 | 0.826 |
| 1010 | 0.988 | 0.891 | 0.833 |
| 2000 | 0.990 | 0.764 | 0.959 |
| 2001 | 0.981 | 0.845 | 0.837 |
| 2002 | 0.979 | 0.848 | 0.896 |
| 2003 | 1.000 | 0.815 | 0.933 |
| 2004 | 1.000 | 0.850 | 0.900 |
| 2005 | 1.000 | 0.878 | 0.921 |
| 2006 | 0.982 | 0.723 | 0.945 |
| 2007 | 1.000 | 0.841 | 0.931 |
