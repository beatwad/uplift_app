from ..datalib.connection import Engine
from .ate import ate
from .uplift import uplift_at_k
import pandas as pd


class Metrics:
    def __init__(self, engine: Engine, config: dict, model_preds: pd.DataFrame) -> dict:
        self.engine = engine
        self.config = config

        self.campaigns = self.engine.get_table("campaigns").compute()
        self.campaigns = pd.merge(self.campaigns, model_preds, on="client_id", how="inner")
        self.campaigns["treatment"] = self.campaigns["treatment"].apply(
            lambda x: 0 if x == "no_offer" else 1
        )

    def ate(self):
        """Calculate ATE"""
        for config in self.config["metrics"]:
            if config["name"] == "ate":
                treatment_col = config["treatment_col"]
                revenue_col = config["revenue_col"]
                discount_col = config["discount_col"]
                break
        else:
            raise ValueError("ATE wasn't find in metrics configuration file.")

        results = {}
        control_groups = []
        target_groups = []

        for group in self.config["groups"]:
            group_name = group["name"]
            if group["treatment_params"]["type"] == "constant":
                control_groups.append(group_name)
            else:
                target_groups.append(group_name)

        # calculate control ATE
        control_df = []
        for group_name in control_groups:
            group_df = self.campaigns.query(f"group == '{group_name}'")
            control_df.append(group_df)
        control_df = pd.concat(control_df)
        results["control"] = ate(control_df, treatment_col, revenue_col, discount_col)

        # calculate target ATE
        target_df = []
        for group_name in target_groups:
            group_df = self.campaigns.query(f"group == '{group_name}'")
            target_df.append(group_df)
        target_df = pd.concat(target_df)
        results["target"] = ate(target_df, treatment_col, revenue_col, discount_col)

        return results

    def uplift_at_k(self):
        """Calculate Uplift at k"""
        for config in self.config["metrics"]:
            if config["name"] == "uplift":
                score_col = config["score_col"]
                treatment_col = config["treatment_col"]
                target_col = config["target_col"]
                k = config["k"]
                break
        else:
            raise ValueError("Uplift wasn't find in metrics configuration file.")

        results = {}
        control_groups = []
        target_groups = []

        for group in self.config["groups"]:
            group_name = group["name"]
            if group["treatment_params"]["type"] == "constant":
                control_groups.append(group_name)
            else:
                target_groups.append(group_name)

        # calculate control uplift
        control_df = []
        for group_name in control_groups:
            group_df = self.campaigns.query(f"group == '{group_name}'")
            control_df.append(group_df)
        control_df = pd.concat(control_df)
        score = control_df[score_col].values
        treatment = control_df[treatment_col].values
        y = control_df[target_col].values
        results["control"] = uplift_at_k(score, treatment, y, k)

        # calculate target uplift
        target_df = []
        for group_name in target_groups:
            group_df = self.campaigns.query(f"group == '{group_name}'")
            target_df.append(group_df)
        target_df = pd.concat(target_df)

        score = target_df[score_col].values
        treatment = target_df[treatment_col].values
        y = target_df[target_col].values
        results["target"] = uplift_at_k(score, treatment, y, k)

        return results
