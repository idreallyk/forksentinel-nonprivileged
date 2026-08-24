# Forklift dock eval report

## Success rates

| policy | slot | phase | n | success | rate | wilson 95% CI |
|---|---|---|---|---|---|---|
| oft | R3s4 | insert | 30 | 1 | 3.3% | [0.6%, 16.7%] |
| oft | R3s7 | insert | 20 | 0 | 0.0% | [0.0%, 16.1%] |
| pi05 | R3s4 | insert | 30 | 0 | 0.0% | [0.0%, 11.4%] |
| pi05 | R3s7 | insert | 20 | 0 | 0.0% | [0.0%, 16.1%] |

## Paired comparison (McNemar exact, identical initial conditions)

- R3s4 insert: **oft** vs **pi05** on 30 paired trials -> only-oft-wins 1, only-pi05-wins 0, p = 1.0000
- R3s7 insert: **oft** vs **pi05** on 20 paired trials -> only-oft-wins 0, only-pi05-wins 0, p = 1.0000

## Success rate by initial lateral offset |lateral| (m)

| policy | slot | phase | <=0.03 | 0.03-0.06 | >0.06 |
|---|---|---|---|---|---|
| oft | R3s4 | insert | 0/1 | 0/21 | 1/8 |
| oft | R3s7 | insert | 0/1 | 0/13 | 0/6 |
| pi05 | R3s4 | insert | 0/1 | 0/21 | 0/8 |
| pi05 | R3s7 | insert | 0/1 | 0/13 | 0/6 |

## Failure reasons

| policy | slot | phase | reason | count |
|---|---|---|---|---|
| oft | R3s4 | insert | rear_collision | 29 |
| oft | R3s7 | insert | rear_collision | 20 |
| pi05 | R3s4 | insert | rear_collision | 30 |
| pi05 | R3s7 | insert | rear_collision | 20 |

## Successful-trial metrics (mean)

| policy | slot | phase | entry e_lat mm | entry e_yaw deg | duration s | borderline frames |
|---|---|---|---|---|---|---|
| oft | R3s4 | insert | 31.40 | 0.01 | 15.60 | 2.00 |

