from gymnasium.envs.registration import register

register(
    id="CropMarket-v0",
    entry_point="environment.custom_env:CropMarketEnv",
)
