"""Directional link-rate assumptions for newly generated remote-sensing scenes."""
from typing import Annotated

from pydantic import Field, FiniteFloat

from astermind.common.contracts import Contract


Gbps = Annotated[FiniteFloat, Field(gt=0)]


class PhotoLinkRates(Contract):
    ground_uplink_gbps: Gbps = 10
    ground_downlink_gbps: Gbps = 20
    optical_terminal_gbps: Gbps = 200

    def profiles(self, *optical_kinds):
        def rf(rate):
            return dict(capacity_model="fixed", bandwidth_bps=rate * 1e9,
                        setup_time_s=.1, max_distance_km=2500)

        profiles = dict(ground_uplink=rf(self.ground_uplink_gbps), ground_downlink=rf(self.ground_downlink_gbps),
                        sgl=dict(rf(max(self.ground_uplink_gbps, self.ground_downlink_gbps)),
                                 uplink_profile="ground_uplink", downlink_profile="ground_downlink"))
        for kind in optical_kinds:
            profiles[kind] = dict(capacity_model="islsim", bandwidth_bps=self.optical_terminal_gbps * 1e9,
                                  setup_time_s=2, max_distance_km=4000)
        return profiles
