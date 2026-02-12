import pandas as pd

MARGIN_RATE = 0.2
POINT_TO_RUB = 0.1
COMMUNICATION_COST = 1.5

def ate(
    df: pd.DataFrame, 
    treat_col: str,
    revenue_col: str,
    discount_col: str,
    ) -> float:
    # target group
    t = df.query(f"{treat_col} == 1")
    # target revenue
    Rt = t[revenue_col].sum()
    # target cost
    Ct = Rt * (1 - MARGIN_RATE)
    # control group
    c = df.query(f"{treat_col} == 0")
    # control revenue
    Rc = c[revenue_col].sum()
    # control cost
    Cc = Rc * (1 - MARGIN_RATE)
    # discount cost 
    dc = df[discount_col].sum() * POINT_TO_RUB
    # communication cost
    dsc = (df[treat_col] == 1).sum() * COMMUNICATION_COST
    # calculate ATE
    ate = (((Rt - Ct) / len(t) - (Rc - Cc) / len(c)) * len(t) - dc - dsc) * ((len(t) + len(c)) / len(t))
    return float(ate)