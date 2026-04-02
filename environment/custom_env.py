"""
CropMarketEnv — A Gymnasium environment simulating a Rwandan smallholder
farmer managing crop health and selling at local markets over a 90-day
growing season.

Mission context: connecting smallholder farmers to markets and giving them
tools to protect their crops using accessible technology.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class CropMarketEnv(gym.Env):
    """
    Observation (12 continuous values):
        0  crop_health      [0, 1]   Overall crop health
        1  growth_stage     [0, 1]   0 = seedling, 1 = fully mature
        2  pest_level       [0, 1]   Current pest infestation severity
        3  disease_level    [0, 1]   Current disease severity
        4  soil_moisture    [0, 1]   Soil moisture level
        5  weather          [0, 1]   0 = drought, 0.5 = normal, 1 = heavy rain
        6  market_price_A   [0, 1]   Normalized price at Market A
        7  market_price_B   [0, 1]   Normalized price at Market B
        8  inventory        [0, 1]   Harvested crop (normalized kg)
        9  budget           [0, 1]   Remaining budget (normalized)
        10 days_remaining   [0, 1]   Fraction of season left
        11 crop_quantity    [0, 1]   Remaining standing crop (normalized)

    Actions (Discrete 8):
        0 = do_nothing
        1 = irrigate            (cost: 15)
        2 = apply_pesticide     (cost: 30)
        3 = apply_fertilizer    (cost: 25)
        4 = scout_pests         (cost: 5)
        5 = harvest             (free — transfers standing crop to inventory)
        6 = sell_market_A       (revenue based on market_price_A * inventory)
        7 = sell_market_B       (revenue based on market_price_B * inventory)
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    # --- action constants ---
    DO_NOTHING = 0
    IRRIGATE = 1
    APPLY_PESTICIDE = 2
    APPLY_FERTILIZER = 3
    SCOUT_PESTS = 4
    HARVEST = 5
    SELL_MARKET_A = 6
    SELL_MARKET_B = 7

    ACTION_NAMES = [
        "Do Nothing", "Irrigate", "Apply Pesticide", "Apply Fertilizer",
        "Scout Pests", "Harvest", "Sell Market A", "Sell Market B",
    ]

    def __init__(self, render_mode=None, season_length=90):
        super().__init__()
        self.render_mode = render_mode
        self.season_length = season_length

        # spaces
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(12,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(8)

        # costs
        self._action_costs = {
            self.IRRIGATE: 15,
            self.APPLY_PESTICIDE: 30,
            self.APPLY_FERTILIZER: 25,
            self.SCOUT_PESTS: 5,
        }

        # internal state (set in reset)
        self._state = None
        self._day = 0
        self._max_budget = 1000.0
        self._max_inventory = 500.0  # kg cap
        self._max_crop = 500.0
        self._scouted = False
        self._renderer = None
        self._last_action = None
        self._last_reward = 0.0
        self._total_revenue = 0.0

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._day = 0
        self._scouted = False
        self._last_action = None
        self._last_reward = 0.0
        self._total_revenue = 0.0

        self._state = {
            "crop_health": 0.9 + self.np_random.uniform(-0.05, 0.05),
            "growth_stage": 0.0,
            "pest_level": self.np_random.uniform(0.0, 0.1),
            "disease_level": self.np_random.uniform(0.0, 0.05),
            "soil_moisture": 0.6 + self.np_random.uniform(-0.1, 0.1),
            "weather": self.np_random.uniform(0.3, 0.7),
            "market_price_A": self.np_random.uniform(0.3, 0.7),
            "market_price_B": self.np_random.uniform(0.3, 0.7),
            "inventory": 0.0,
            "budget": 1.0,  # normalized
            "days_remaining": 1.0,
            "crop_quantity": 1.0,  # full standing crop
        }

        obs = self._get_obs()
        return obs, self._get_info()

    def step(self, action):
        assert self._state is not None, "Call reset() before step()"
        action = int(action)
        reward = 0.0
        s = self._state

        # ---- apply action ----
        cost = self._action_costs.get(action, 0)
        actual_budget = s["budget"] * self._max_budget

        if cost > 0 and actual_budget < cost:
            # can't afford — treat as do_nothing, small penalty
            reward -= 1.0
            action = self.DO_NOTHING
        else:
            actual_budget -= cost
            s["budget"] = np.clip(actual_budget / self._max_budget, 0, 1)

        if action == self.IRRIGATE:
            s["soil_moisture"] = np.clip(s["soil_moisture"] + 0.3, 0, 1)
            reward -= 0.5  # small cost signal

        elif action == self.APPLY_PESTICIDE:
            s["pest_level"] = np.clip(s["pest_level"] - 0.5, 0, 1)
            reward -= 1.0

        elif action == self.APPLY_FERTILIZER:
            s["crop_health"] = np.clip(s["crop_health"] + 0.1, 0, 1)
            reward -= 0.8

        elif action == self.SCOUT_PESTS:
            self._scouted = True
            # scouting reveals true pest risk — modeled as future benefit
            reward -= 0.2

        elif action == self.HARVEST:
            if s["growth_stage"] >= 0.6 and s["crop_quantity"] > 0.1:
                harvest_amt = s["crop_quantity"] * s["crop_health"] * 0.3
                s["inventory"] = np.clip(s["inventory"] + harvest_amt, 0, 1)
                s["crop_quantity"] = np.clip(s["crop_quantity"] - 0.3, 0, 1)
                # After harvest, crops start regrowing from earlier stage
                s["growth_stage"] = max(0.2, s["growth_stage"] - 0.4)
                quality_bonus = harvest_amt * s["crop_health"] * 5.0
                reward += quality_bonus
            else:
                reward -= 2.0  # premature or no crop

        elif action == self.SELL_MARKET_A:
            if s["inventory"] > 0:
                revenue = s["inventory"] * s["market_price_A"] * 20.0
                s["budget"] = np.clip(
                    s["budget"] + revenue / self._max_budget, 0, 1
                )
                reward += revenue
                self._total_revenue += revenue
                s["inventory"] = 0.0
            else:
                reward -= 1.0

        elif action == self.SELL_MARKET_B:
            if s["inventory"] > 0:
                revenue = s["inventory"] * s["market_price_B"] * 20.0
                s["budget"] = np.clip(
                    s["budget"] + revenue / self._max_budget, 0, 1
                )
                reward += revenue
                self._total_revenue += revenue
                s["inventory"] = 0.0
            else:
                reward -= 1.0

        # ---- environment dynamics (daily update) ----
        self._day += 1

        # weather changes
        weather_delta = self.np_random.uniform(-0.15, 0.15)
        s["weather"] = np.clip(s["weather"] + weather_delta, 0, 1)

        # soil moisture decays, affected by weather
        moisture_loss = 0.05 if s["weather"] > 0.3 else 0.12
        moisture_gain = 0.08 if s["weather"] > 0.7 else 0.0
        s["soil_moisture"] = np.clip(
            s["soil_moisture"] - moisture_loss + moisture_gain, 0, 1
        )

        # pest dynamics
        pest_growth = self.np_random.uniform(0.01, 0.06)
        if self._scouted:
            pest_growth *= 0.4  # scouting reduces spread
            self._scouted = False
        if s["weather"] > 0.7:  # humid = more pests
            pest_growth *= 1.5
        s["pest_level"] = np.clip(s["pest_level"] + pest_growth, 0, 1)

        # disease dynamics
        disease_growth = self.np_random.uniform(0.005, 0.03)
        if s["pest_level"] > 0.5:  # high pests promote disease
            disease_growth *= 2.0
        s["disease_level"] = np.clip(s["disease_level"] + disease_growth, 0, 1)

        # crop health affected by pests, disease, moisture
        health_decay = (s["pest_level"] * 0.08 + s["disease_level"] * 0.06 +
                        max(0, 0.3 - s["soil_moisture"]) * 0.1)
        health_regen = 0.03 if s["soil_moisture"] > 0.4 else 0.005
        s["crop_health"] = np.clip(
            s["crop_health"] - health_decay + health_regen, 0, 1
        )

        # crop growth (only if healthy enough)
        if s["crop_health"] > 0.3:
            growth_rate = 0.015 * s["crop_health"]
            s["growth_stage"] = np.clip(s["growth_stage"] + growth_rate, 0, 1)

        # crop quantity naturally regrows if there's some remaining
        if s["crop_quantity"] > 0.05 and s["crop_health"] > 0.2:
            regrowth = 0.01 * s["crop_health"] * s["soil_moisture"]
            s["crop_quantity"] = np.clip(s["crop_quantity"] + regrowth, 0, 1)

        # market price fluctuation
        for key in ["market_price_A", "market_price_B"]:
            delta = self.np_random.uniform(-0.08, 0.08)
            s[key] = np.clip(s[key] + delta, 0.1, 1.0)

        s["days_remaining"] = max(0, 1.0 - self._day / self.season_length)

        # ---- daily crop health reward signal ----
        reward += s["crop_health"] * 0.5  # encourage keeping crops alive

        # ---- check terminal conditions ----
        terminated = False
        truncated = False

        if s["crop_health"] <= 0.0 and s["crop_quantity"] > 0.1:
            terminated = True
            reward -= 20.0  # crop failure penalty

        if self._day >= self.season_length:
            truncated = True
            # end-of-season bonus for remaining inventory + budget
            end_bonus = (s["inventory"] * 10.0 + s["budget"] * 5.0 +
                         s["crop_health"] * s["crop_quantity"] * 8.0)
            reward += end_bonus

        self._last_action = action
        self._last_reward = reward

        obs = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self.render()

        return obs, float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode is None:
            return None
        # lazy import renderer
        if self._renderer is None:
            from environment.rendering import CropMarketRenderer
            self._renderer = CropMarketRenderer()
        return self._renderer.render(
            state=self._state,
            day=self._day,
            season_length=self.season_length,
            last_action=self._last_action,
            last_reward=self._last_reward,
            total_revenue=self._total_revenue,
            action_names=self.ACTION_NAMES,
            render_mode=self.render_mode,
            fps=self.metadata.get("render_fps", 10),
        )

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_obs(self):
        s = self._state
        return np.array([
            s["crop_health"], s["growth_stage"], s["pest_level"],
            s["disease_level"], s["soil_moisture"], s["weather"],
            s["market_price_A"], s["market_price_B"],
            s["inventory"], s["budget"], s["days_remaining"],
            s["crop_quantity"],
        ], dtype=np.float32)

    def _get_info(self):
        return {
            "day": self._day,
            "budget_actual": self._state["budget"] * self._max_budget,
            "total_revenue": self._total_revenue,
        }
