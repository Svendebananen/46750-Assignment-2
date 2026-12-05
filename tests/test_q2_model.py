import dataclasses
import unittest

import gurobipy as gp
from gurobipy import GRB

from src.data_loader import apply_final_soc_rule, load_community
from src.model import CommunityModel, ContractMode
from src.q1_analysis import community_settlement
from src.q2_model import DynamicPricingCommunityModel, internal_price_of_C


class DynamicPricingAtInternalPricesTests(unittest.TestCase):
    """DP with the posted prices fixed at C's internal prices lambda^C reproduces C (base case, d1)."""

    @classmethod
    def setUpClass(cls):
        cls.com = apply_final_soc_rule(load_community("base"), "initial", 0.0)
        cls.C = CommunityModel(cls.com, contract_mode=ContractMode.COMMUNITY).build()
        cls.rC = cls.C.solve()
        cls.lam = internal_price_of_C(cls.C)
        dp = DynamicPricingCommunityModel(cls.com, time_limit=120).build()
        for t in dp.T:
            dp.var["price"][t].LB = dp.var["price"][t].UB = cls.lam[t]
        cls.r = dp.solve()

    def test_welfare_equals_central_dispatch(self):
        self.assertAlmostEqual(self.r.meta["welfare_cost"], self.rC.objective, places=4)

    def test_complementarity_holds(self):
        self.assertLess(self.r.meta["validation"]["max_complementarity_residual"], 1e-6)

    def test_member_costs_equal_their_own_best_response(self):
        for d in self.com.members:
            one = CommunityModel(dataclasses.replace(self.com, members=[d]), contract_mode=ContractMode.NONE).build()
            m = one.m
            m.setObjective(gp.quicksum(self.lam[t] * (one.var["import"][0, t] - one.var["export"][0, t])
                                       + d.pv_marginal_cost * one._member_var("pv", 0, t)
                                       + d.linear_disutility * one.var["deviation"][0, t] for t in one.T),
                           GRB.MINIMIZE)
            m.optimize()
            with self.subTest(member=d.consumer_id):
                self.assertAlmostEqual(m.ObjVal, self.r.meta["member_operating_costs"][d.consumer_id], places=6)

    def test_member_costs_of_c_are_the_dual_settlement(self):
        settlement, _ = community_settlement(self.C, self.com, 0.0)          # Question 1 settlement at lambda^C
        for cid, cost in self.rC.meta["member_operating_costs"].items():
            self.assertAlmostEqual(cost, settlement[cid], places=6)


if __name__ == "__main__":
    unittest.main()
