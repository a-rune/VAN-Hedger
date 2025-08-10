from sim.pricer import bs_price
def test_monotonic_vol():
    S, K, tau = 100.0, 100.0, 0.5
    p1 = bs_price(S,K,tau,0.1,call=True)
    p2 = bs_price(S,K,tau,0.2,call=True)
    assert p2 > p1
