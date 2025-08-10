def trade_cost(a, linear=0.0, proportional_bps=0.0, price=1.0):
    return float(linear + (proportional_bps * 1e-4) * abs(a) * price)
