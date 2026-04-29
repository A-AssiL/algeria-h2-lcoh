"""
utils.py — Financial helpers for the Algeria LCOH calculator.
No CSV dependency. Pure math only.
Data comes from atlite/ERA5 via atlite_grid.py.

================================================================================
OVERVIEW
================================================================================
This module provides financial and economic calculations for evaluating the
Levelised Cost of Hydrogen (LCOH) production in Algeria. It includes:

1. TechEconomicParams: A named tuple that bundles all technology cost 
   parameters (CAPEX, OPEX, lifetime, efficiency) for each component of
   a green hydrogen system:
   - Solar PV
   - Wind turbines
   - PEM electrolyzers
   - H2 storage (salt caverns or tanks)
   - Battery energy storage

2. DEFAULT_PARAMS: Pre-configured baseline values representing typical
   2024 costs for green hydrogen projects in North Africa.

3. annuity_factor(): Calculates the Capital Recovery Factor (CRF) which
   converts capital costs into equivalent annual payments over a project's
   lifetime, accounting for the time value of money.

================================================================================
USAGE
================================================================================
from utils import TechEconomicParams, DEFAULT_PARAMS, annuity_factor, LHV_H2

# Use default parameters
params = DEFAULT_PARAMS

# Or create custom parameters
custom = TechEconomicParams(
    discount_rate=0.07,           # 7% WACC
    project_lifetime=20,          # 20-year project life
    solar_capex=350.0,            # USD/kW for solar
    electrolyzer_efficiency=50.0, # kWh/kg H2 (better efficiency)
    ...
)

# Calculate annual cost factor
crf = annuity_factor(params.discount_rate, params.project_lifetime)
annual_solar_cost = params.solar_capex * crf  # USD/kW-year
"""

from __future__ import annotations
from typing import NamedTuple

# ==============================================================================
# CONSTANTS
# ==============================================================================

# Lower Heating Value of hydrogen: 33.33 kWh per kg H2
# This is the usable energy content when H2 is burned.
# Source: NIST WebBook - hydrogen properties
# 
# Note: Higher Heating Value (HHV) = 39.4 kWh/kg, but practical systems
# operate at LHV because condensation heat is typically not recovered.
LHV_H2 = 33.33  # kWh per kg H2


# ==============================================================================
# DATA STRUCTURES
# ==============================================================================

class TechEconomicParams(NamedTuple):
    """
    Technology and economic parameters for green hydrogen cost modeling.
    
    This NamedTuple bundles all financial assumptions needed to calculate
    the Levelised Cost of Hydrogen (LCOH). Each field represents either:
    - A cost (CAPEX/OPEX) in USD
    - A performance metric (efficiency, lifetime)
    - A financial metric (discount rate, exchange rate)
    
    Units:
    ------
    - CAPEX: USD per unit (kW for power, kg for storage)
    - OPEX: fraction of CAPEX per year (e.g., 0.015 = 1.5% of CAPEX/yr)
    - Lifetime: years
    - Efficiency: kWh per kg H2 (electrolyzer) or unitless (battery round-trip)
    - Exchange rate: Algerian Dinar per USD
    
    Example:
    --------
    >>> params = TechEconomicParams(
    ...     discount_rate=0.08,      # 8% weighted average cost of capital
    ...     project_lifetime=25,     # 25-year PPA duration
    ...     solar_capex=400.0,       # $400/kW for solar PV
    ...     electrolyzer_efficiency=55.0,  # 55 kWh electricity per kg H2
    ... )
    >>> print(f"Solar CAPEX: ${params.solar_capex}/kW")
    """
    
    # ─────────────────────────────────────────────────────────────────────────
    # FINANCIAL PARAMETERS
    # ─────────────────────────────────────────────────────────────────────────
    # These define the overall project economics and financing terms.
    
    discount_rate:          float   # WACC (Weighted Average Cost of Capital)
                                   # Represents the return required by investors.
                                   # Range: 0.03-0.15 (3-15%) depending on risk.
    
    project_lifetime:       int     # Years the project operates under PPA
                                   # Must match debt tenor and equipment life.
                                   # Typical: 15-30 years
    
    grid_price_dzd:         float   # Electricity price from grid (DZD/kWh)
                                   # Algeria's regulated industrial tariff.
                                   # Range: 3-25 DZD/kWh depending on voltage level
    
    dzd_to_usd:             float   # Exchange rate: Algerian Dinar per USD
                                   # Central Bank of Algeria rate.
                                   # Note: Use parallel market rate for cash transactions
                                   # Range: 130-150 DZD/USD (2024)

    # ─────────────────────────────────────────────────────────────────────────
    # SOLAR PV PARAMETERS
    # ─────────────────────────────────────────────────────────────────────────
    # Utility-scale PV in Algeria: $300-500/kW (2024)
    # Includes modules, inverters, mounting, wiring, EPC
    
    solar_capex:            float   # USD per kW of installed PV capacity
                                   # 400 USD/kW = typical for 2024 North Africa
                                   # Includes: modules, inverters, transformers,
                                   #           mounting, land, grid connection
    
    solar_opex_pct:         float   # Annual O&M cost as fraction of CAPEX
                                   # 1.5% = $6/kW-year for $400/kW system
                                   # Includes: cleaning, vegetation, monitoring,
                                   #           inverter replacement fund
    
    solar_lifetime:         int     # Panel degradation period (years)
                                   # 25 years = industry standard for warranty
                                   # Power output degrades ~0.5%/year

    # ─────────────────────────────────────────────────────────────────────────
    # WIND TURBINE PARAMETERS
    # ─────────────────────────────────────────────────────────────────────────
    # Onshore wind in Algeria: $1200-1600/kW (2024)
    # High capacity factors (35-45%) due to strong Saharan winds
    
    wind_capex:             float   # USD per kW of installed wind capacity
                                   # 1400 USD/kW = typical for 2024
                                   # Includes: turbine, tower, foundation,
                                   #           grid substation, roads
    
    wind_opex_pct:          float   # Annual O&M cost as fraction of CAPEX
                                   # 2.5% = $35/kW-year for $1400/kW system
                                   # Higher than solar due to moving parts
    
    wind_lifetime:          int     # Turbine operational life (years)
                                   # 25 years = standard for onshore
                                   # Major component overhaul at year 12-15

    # ─────────────────────────────────────────────────────────────────────────
    # ELECTROLYZER PARAMETERS
    # ─────────────────────────────────────────────────────────────────────────
    # PEM electrolyzers: $400-1000/kW (2024)
    # Fast ramp times ideal for variable renewable operation
    
    electrolyzer_capex:     float   # USD per kW of electrolyzer capacity
                                   # 700 USD/kW = typical for 2024
                                   # Stack (catalyst, membrane) + balance of plant
    
    electrolyzer_opex_pct:  float   # Annual O&M as fraction of CAPEX
                                   # 3% = $21/kW-year for 700 USD/kW system
                                   # Includes: stack replacement, water treatment
    
    electrolyzer_efficiency:float   # kWh electricity consumed per kg H2
                                   # 55 kWh/kg = typical PEM efficiency (2024)
                                   # Lower = better (more H2 per kWh)
                                   # Range: 45-65 kWh/kg depending on technology
    
    electrolyzer_lifetime:   int     # Stack replacement interval (years)
                                   # 15 years = typical for PEM stacks
                                   # Degradation: ~0.5-1% performance loss/year

    # ─────────────────────────────────────────────────────────────────────────
    # HYDROGEN STORAGE PARAMETERS
    # ─────────────────────────────────────────────────────────────────────────
    # Salt cavern storage: $1-3/kg (very cheap, long duration)
    # Pressured tanks: $10-15/kg (expensive, short duration)
    
    h2_storage_capex:       float   # USD per kg of H2 storage capacity
                                   # 12 USD/kg = salt cavern (typical in Algeria)
                                   # 15 USD/kg = tank storage (expensive option)
                                   # Caverns: one-time drilling, then minimal cost
    
    h2_storage_opex_pct:    float   # Annual O&M as fraction of CAPEX
                                   # 1% = $0.12/kg-year for $12/kg system
                                   # Compression, monitoring, leak detection
    
    h2_storage_lifetime:    int     # Storage facility life (years)
                                   # 25+ years for salt caverns
                                   # Caverns can operate 30-50 years

    # ─────────────────────────────────────────────────────────────────────────
    # BATTERY STORAGE PARAMETERS
    # ─────────────────────────────────────────────────────────────────────────
    # Li-ion batteries: $200-400/kWh (2024)
    # Used for short-term balancing and frequency regulation
    
    battery_capex:          float   # USD per kWh of battery storage
                                   # 250 USD/kWh = typical for 2024
                                   # Includes: cells, BMS, thermal management,
                                   #           containers, installation
    
    battery_opex_pct:       float   # Annual O&M as fraction of CAPEX
                                   # 1% = $2.5/kWh-year for 250 USD/kWh
                                   # Minimal maintenance for Li-ion
    
    battery_lifetime:       int     # Battery calendar life (years)
                                   # 15 years = typical warranty period
                                   # Cycle life: 3000-5000 cycles at 80% DoD
    
    battery_efficiency:     float   # Round-trip efficiency (0-1)
                                   # 0.90 = 90% (10% losses in charge/discharge)
                                   # Includes: inverter, thermal, auxiliary losses


# ==============================================================================
# DEFAULT PARAMETERS
# ==============================================================================

# Baseline assumptions for a typical green hydrogen project in Algeria.
# These values represent 2024 cost estimates and should be updated periodically
# to reflect market conditions. Sources include:
# - IEA Hydrogen Report 2023
# - IRENA Renewable Power Generation Costs 2023
# - BloombergNEF Hydrogen Economy Outlook 2024
# - Vendor quotes from European/Middle East suppliers

DEFAULT_PARAMS = TechEconomicParams(
    # Financial
    discount_rate=0.08,          # 8% WACC - typical for emerging market projects
    project_lifetime=25,        # 25-year PPA term
    grid_price_dzd=9.0,         # 9 DZD/kWh - medium voltage industrial tariff
    dzd_to_usd=134.5,          # 134.5 DZD/USD - official rate (2024)
    
    # Solar PV (utility-scale in Sahara)
    solar_capex=400.0,          # $400/kW - competitive with global benchmarks
    solar_opex_pct=0.015,      # 1.5% of CAPEX/year
    solar_lifetime=25,         # 25-year panel warranty
    
    # Wind (onshore in Saharan margins)
    wind_capex=1400.0,         # $1400/kW - higher than solar due to complexity
    wind_opex_pct=0.025,       # 2.5% of CAPEX/year
    wind_lifetime=25,          # 25-year turbine life
    
    # Electrolyzer (PEM technology)
    electrolyzer_capex=700.0,  # $700/kW - PEM stack + balance of plant
    electrolyzer_opex_pct=0.03, # 3% of CAPEX/year
    electrolyzer_efficiency=55.0, # 55 kWh/kg - typical PEM efficiency
    electrolyzer_lifetime=15,  # 15-year stack life
    
    # H2 Storage (salt cavern - Algeria has potential)
    h2_storage_capex=12.0,    # $12/kg - very cheap long-term storage
    h2_storage_opex_pct=0.01, # 1% of CAPEX/year
    h2_storage_lifetime=25,   # 25+ year cavern life
    
    # Battery (Li-ion for short-term balancing)
    battery_capex=250.0,      # $250/kWh - utility-scale battery
    battery_opex_pct=0.01,    # 1% of CAPEX/year
    battery_lifetime=15,      # 15-year calendar life
    battery_efficiency=0.90, # 90% round-trip efficiency
)


# ==============================================================================
# FINANCIAL FUNCTIONS
# ==============================================================================

def annuity_factor(discount_rate: float, lifetime: int) -> float:
    """
    Calculate the Capital Recovery Factor (CRF), also known as annuity factor.
    
    The CRF converts a present value (PV) into an equivalent annual payment
    over a specified time period, accounting for the time value of money.
    It's the inverse of the present value of an annuity.
    
    Mathematical Formula:
    ---------------------
        CRF = r(1+r)^n / [(1+r)^n - 1]
    
    Where:
        r = discount rate (per period)
        n = number of periods (years)
    
    Special Cases:
    --------------
        - If r = 0: CRF = 1/n (no interest, simple division)
        - If n = 1: CRF = 1 (single period, no interest effect)
    
    Parameters
    ----------
    discount_rate : float
        The discount rate (WACC) as a decimal. For example, 0.08 for 8%.
        This represents the project's cost of capital or required return.
    
    lifetime : int
        The number of years over which costs are annualised.
        Typically matches the PPA term or equipment lifetime.
    
    Returns
    -------
    float
        The capital recovery factor (unitless). Multiply by CAPEX to get
        the equivalent annual cost in USD/kW-year.
    
    Example
    -------
    >>> # Calculate annualised cost for a $400/kW solar system over 25 years
    >>> # at 8% discount rate
    >>> crf = annuity_factor(0.08, 25)
    >>> annual_cost = 400 * crf  # = $40.12/kW-year
    >>> print(f"CRF = {crf:.4f}")
    0.1003
    >>> print(f"Annual cost = ${annual_cost:.2f}/kW-year")
    $40.12/kW-year
    
    Notes
    -----
    The annuity factor is used in LCOH calculations to convert one-time
    capital expenditures (CAPEX) into equivalent annual costs. This allows
    comparison of projects with different capital intensities and lifetimes.
    
    For example, a $400/kW solar system with CRF=0.10 has the same annual
    cost as paying $40/kW every year for 25 years.
    
    Relationship to other financial metrics:
    - Present Value (PV): PV = Annual Payment / CRF
    - Future Value (FV): FV = Annual Payment × [(1+r)^n - 1] / r
    """
    r, n = discount_rate, lifetime
    
    # Handle special case: zero discount rate
    # In this case, simply divide by number of years (no interest)
    if r == 0:
        return 1.0 / n
    
    # Standard formula: r(1+r)^n / [(1+r)^n - 1]
    # This gives the annual payment as a fraction of initial investment
    return (r * (1 + r) ** n) / ((1 + r) ** n - 1)


# ==============================================================================
# MAIN EXECUTION (for testing)
# ==============================================================================

if __name__ == "__main__":
    # This block runs only when utils.py is executed directly
    # (not when imported as a module)
    
    print("=" * 60)
    print("Algeria H2 LCOH Calculator - Utility Functions Test")
    print("=" * 60)
    
    # Test annuity factor calculation
    crf = annuity_factor(0.08, 25)
    print(f"\nannuity_factor(0.08, 25) = {crf:.6f}")
    print("  → At 8% discount rate over 25 years, each $1 of investment")
    print("    costs $0.1003 annually per dollar of capital.")
    
    # Display default parameters
    print(f"\nDEFAULT_PARAMS.solar_capex = ${DEFAULT_PARAMS.solar_capex}/kW")
    print(f"DEFAULT_PARAMS.electrolyzer_efficiency = {DEFAULT_PARAMS.electrolyzer_efficiency} kWh/kg H2")
    print(f"DEFAULT_PARAMS.dzd_to_usd = {DEFAULT_PARAMS.dzd_to_usd} DZD/USD")
    
    # Display hydrogen energy content
    print(f"\nLHV_H2 = {LHV_H2} kWh/kg")
    print("  → Lower Heating Value of hydrogen")
    print("    (energy available when H2 is burned)")
    
    print("\n" + "=" * 60)
    print("✓ utils.py loaded successfully")
    print("=" * 60)
