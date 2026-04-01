"""
Pygame-based renderer for CropMarketEnv.

Displays a top-down farm view with crop health indicators, weather,
market prices, budget, inventory, and an action log.
"""

import numpy as np

try:
    import pygame
except ImportError:
    pygame = None


# colour palette
_COLORS = {
    "bg": (30, 30, 46),
    "panel": (45, 45, 65),
    "panel_border": (80, 80, 110),
    "text": (220, 220, 230),
    "text_dim": (140, 140, 160),
    "healthy": (76, 175, 80),
    "warning": (255, 193, 7),
    "danger": (244, 67, 54),
    "water": (33, 150, 243),
    "sun": (255, 235, 59),
    "rain": (100, 149, 237),
    "market_a": (0, 188, 212),
    "market_b": (156, 39, 176),
    "gold": (255, 215, 0),
    "harvest": (139, 195, 74),
    "grid_line": (60, 60, 80),
    "soil": (101, 67, 33),
    "pest": (255, 87, 34),
}

WINDOW_W, WINDOW_H = 960, 640
FARM_W = 600
PANEL_X = FARM_W + 20
PANEL_W = WINDOW_W - FARM_W - 40
GRID_ROWS, GRID_COLS = 6, 8


class CropMarketRenderer:
    def __init__(self):
        if pygame is None:
            raise ImportError("pygame is required for rendering")
        self._screen = None
        self._clock = None
        self._font = None
        self._font_lg = None
        self._font_sm = None
        self._initialised = False

    def _init_display(self):
        if self._initialised:
            return
        pygame.init()
        pygame.display.set_caption("🌾 Crop & Market Agent — Rwanda")
        self._screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        self._clock = pygame.time.Clock()
        self._font = pygame.font.SysFont("monospace", 16, bold=False)
        self._font_lg = pygame.font.SysFont("monospace", 20, bold=True)
        self._font_sm = pygame.font.SysFont("monospace", 13)
        self._initialised = True

    def render(self, state, day, season_length, last_action, last_reward,
               total_revenue, action_names, render_mode="human", fps=10):
        self._init_display()

        # process pygame events so the window stays responsive
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return None

        self._screen.fill(_COLORS["bg"])

        self._draw_farm(state)
        self._draw_panel(state, day, season_length, last_action,
                         last_reward, total_revenue, action_names)

        pygame.display.flip()
        self._clock.tick(fps)

        if render_mode == "rgb_array":
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(self._screen)),
                axes=(1, 0, 2),
            )
        return None

    # ------------------------------------------------------------------
    # Farm grid
    # ------------------------------------------------------------------

    def _draw_farm(self, state):
        # title
        title = self._font_lg.render("Farm Plot", True, _COLORS["text"])
        self._screen.blit(title, (20, 10))

        margin_top = 40
        cell_w = (FARM_W - 40) // GRID_COLS
        cell_h = (WINDOW_H - margin_top - 40) // GRID_ROWS

        crop_health = state["crop_health"]
        growth = state["growth_stage"]
        pest = state["pest_level"]
        crop_qty = state["crop_quantity"]

        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                x = 20 + c * cell_w
                y = margin_top + r * cell_h

                # base soil colour
                pygame.draw.rect(self._screen, _COLORS["soil"],
                                 (x, y, cell_w - 2, cell_h - 2), border_radius=3)

                # crop presence varies across grid (some cells may be harvested)
                cell_crop = crop_qty - (r * GRID_COLS + c) / (GRID_ROWS * GRID_COLS) * (1 - crop_qty)
                cell_crop = max(0, min(1, cell_crop))

                if cell_crop > 0.05:
                    # interpolate green→yellow→red based on health
                    g = int(80 + 140 * crop_health)
                    r_col = int(60 + 180 * (1 - crop_health))
                    b = 30
                    crop_color = (min(255, r_col), min(255, g), b)

                    # crop size based on growth stage
                    inner_margin = int((1 - growth * 0.8) * cell_w * 0.3)
                    cx = x + inner_margin
                    cy = y + inner_margin
                    cw = cell_w - 2 - 2 * inner_margin
                    ch = cell_h - 2 - 2 * inner_margin
                    if cw > 2 and ch > 2:
                        pygame.draw.rect(self._screen, crop_color,
                                         (cx, cy, cw, ch), border_radius=4)

                    # pest dots
                    if pest > 0.3:
                        n_dots = int(pest * 5)
                        for _ in range(n_dots):
                            dx = np.random.randint(x + 4, x + cell_w - 6)
                            dy = np.random.randint(y + 4, y + cell_h - 6)
                            pygame.draw.circle(self._screen, _COLORS["pest"],
                                               (dx, dy), 2)

                # grid border
                pygame.draw.rect(self._screen, _COLORS["grid_line"],
                                 (x, y, cell_w - 2, cell_h - 2), 1,
                                 border_radius=3)

    # ------------------------------------------------------------------
    # Info panel
    # ------------------------------------------------------------------

    def _draw_panel(self, state, day, season_length, last_action,
                    last_reward, total_revenue, action_names):
        px = PANEL_X
        py = 10
        line_h = 26

        def label(text, color=_COLORS["text"], font=None):
            nonlocal py
            f = font or self._font
            surf = f.render(text, True, color)
            self._screen.blit(surf, (px, py))
            py += line_h

        def bar(x, y, w, h, value, color):
            pygame.draw.rect(self._screen, _COLORS["panel"], (x, y, w, h),
                             border_radius=3)
            fill_w = max(0, int(w * np.clip(value, 0, 1)))
            pygame.draw.rect(self._screen, color, (x, y, fill_w, h),
                             border_radius=3)
            pygame.draw.rect(self._screen, _COLORS["panel_border"],
                             (x, y, w, h), 1, border_radius=3)

        # header
        label(f"Day {day}/{season_length}", font=self._font_lg)
        py += 4

        # weather
        w = state["weather"]
        w_label = "Drought" if w < 0.3 else "Rainy" if w > 0.7 else "Normal"
        w_color = _COLORS["sun"] if w < 0.3 else _COLORS["rain"] if w > 0.7 else _COLORS["text"]
        label(f"Weather: {w_label} ({w:.2f})", w_color)
        py += 4

        # bars
        metrics = [
            ("Crop Health", state["crop_health"],
             _COLORS["healthy"] if state["crop_health"] > 0.5 else _COLORS["danger"]),
            ("Growth", state["growth_stage"], _COLORS["harvest"]),
            ("Soil Moisture", state["soil_moisture"], _COLORS["water"]),
            ("Pest Level", state["pest_level"],
             _COLORS["danger"] if state["pest_level"] > 0.5 else _COLORS["warning"]),
            ("Disease", state["disease_level"],
             _COLORS["danger"] if state["disease_level"] > 0.5 else _COLORS["warning"]),
        ]
        for name, val, color in metrics:
            label(f"{name}: {val:.2f}", _COLORS["text_dim"], self._font_sm)
            bar(px, py, PANEL_W, 14, val, color)
            py += 20

        py += 6

        # market prices
        label("Markets", font=self._font_lg)
        label(f"  Market A: {state['market_price_A']:.2f}", _COLORS["market_a"])
        label(f"  Market B: {state['market_price_B']:.2f}", _COLORS["market_b"])
        py += 4

        # inventory + budget
        budget_actual = state["budget"] * 1000
        label(f"Inventory: {state['inventory']:.2f}", _COLORS["harvest"])
        label(f"Budget: {budget_actual:.0f} RWF", _COLORS["gold"])
        label(f"Revenue: {total_revenue:.1f}", _COLORS["gold"])
        py += 6

        # last action
        action_str = action_names[last_action] if last_action is not None else "—"
        label(f"Action: {action_str}", _COLORS["text"], self._font_lg)
        r_color = _COLORS["healthy"] if last_reward >= 0 else _COLORS["danger"]
        label(f"Reward: {last_reward:+.2f}", r_color)

    # ------------------------------------------------------------------
    def close(self):
        if pygame is not None and self._initialised:
            pygame.quit()
            self._initialised = False
            self._screen = None
