"""Display names of the tables (cosmetic only)."""
import pandas as pd
from .config import path
_n = dict(rd_insurancedatadataohlsson='Ohlsson', rd_nlmemathachieve='MathAchieve', rd_aercps1988='CPS1988', rd_openintroseattlepets='SeattlePets', rd_openintrocomics='Comics',
          rd_crimedatasetspoliceshootingstbldf='PoliceShootings', rd_ecdatvietnamh='VietNamH', rd_aerhealthinsurance='HealthIns',
          rd_countmdvis='MDVis', rd_cardatagssvocab='GSSvocab', rd_aergss7402='GSS7402', rd_meddatasetssmokingtbldf='Smoking', rd_fivethirtyeightpolicedeaths='PoliceDeaths', rd_stat2datasuicidechina='SuicideChina', rd_mlmrevhsb82='Hsb82', rd_mstateebmt3='EBMT3',
          rd_causaldatamortgages='Mortgages', rd_mlmrevscotssec='ScotsSec', rd_cardataces11='CES11', rd_cardatachile='Chile',
          rd_mstateebmt2='EBMT2', rd_aersmokeban='SmokeBan', rd_openintromilitary='Military', rd_openintroacs12='ACS12',
          ncvoter='NCVoter', chess='Chess', airport='Airport', nursery='Nursery', tictactoe='Tic-Tac-Toe', claims='Claims', dblp10k='DBLP-10k',
          rayyan='Rayyan', movies='Movies', flights='Flights', beers='Beers', titanic='Titanic', car='Car', balance='Balance', breast='Breast',
          irish='Irish', dmft='DMFT')
_f = [pd.read_csv(path('results', 'screen', f)) for f in ('candidates.csv', 'candidates2.csv') if __import__('os').path.exists(path('results', 'screen', f))]
_c = pd.concat(_f).set_index('name').Item.to_dict() if _f else {}
nice = lambda d: _n.get(d.rstrip('+'), str(_c.get(d.rstrip('+'), d.rstrip('+'))))
