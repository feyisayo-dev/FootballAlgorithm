"""League-name <-> football-data division code tables (one copy, lower-case keys)."""

LEAGUE_TO_DIV = {
    "england premier league": "E0", "england championship": "E1",
    "england league 1": "E2", "england league 2": "E3",
    "spain laliga": "SP1", "spain laliga 2": "SP2",
    "italy serie a": "I1", "italy serie b": "I2",
    "germany bundesliga": "D1", "germany 2. bundesliga": "D2",
    "france ligue 1": "F1", "france ligue 2": "F2",
    "netherlands eredivisie": "N1", "belgium pro league": "B1",
    "portugal liga portugal": "P1", "turkiye super lig": "T1",
    "scotland premiership": "SC0", "norway eliteserien": "NOR",
}
DIV_TO_LEAGUE = {code: name.title() for name, code in LEAGUE_TO_DIV.items()}
