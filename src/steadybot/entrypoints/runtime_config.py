"""Inject measured MJCF physical geometry into controller config."""
from dataclasses import replace

def with_balance_geometry(config, geometry):
    return replace(config,
        motion=replace(config.motion,total_mass_kg=geometry.total_mass_kg,com_height_above_axle_m=geometry.height_above_axle_m,wheel_radius_m=config.balance.wheel_radius_m),
        leg=replace(config.leg,load_compensation=replace(config.leg.load_compensation,total_robot_mass_kg=geometry.total_mass_kg)))
