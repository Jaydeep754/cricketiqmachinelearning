"""
scripts/build_season_rosters.py
Constructs the authoritative season-aware roster database (data/authoritative_rosters.json),
controlled overrides (data/roster_overrides.json), and canonical memberships (data/squad_memberships.csv).
"""
import copy
import json
import csv
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.player_registry import GLOBAL_PLAYER_REGISTRY
from src.data_loader import CURRENT_TEAMS

TEAM_IDS = {
    "Chennai Super Kings": "CSK",
    "Mumbai Indians": "MI",
    "Royal Challengers Bengaluru": "RCB",
    "Kolkata Knight Riders": "KKR",
    "Sunrisers Hyderabad": "SRH",
    "Delhi Capitals": "DC",
    "Punjab Kings": "PBKS",
    "Rajasthan Royals": "RR",
    "Lucknow Super Giants": "LSG",
    "Gujarat Titans": "GT",
}

# ═════════════════════════════════════════════════════════════════════════════
# 1. AUTHORITATIVE ROSTERS BY SEASON
# ═════════════════════════════════════════════════════════════════════════════

# 2025 Rosters (Jeddah mega-auction). 2026 is derived from these below.
ROSTERS_2025 = {
    "metadata": {
        "season": "2025",
        "cycle": "2025-2027 Mega-Auction Cycle",
        "source": "BCCI Official IPL Player Auction (Jeddah, Nov 2024) + Confirmed Retentions",
        "source_date": "2024-11-25",
        "verification_status": "verified"
    },
    "teams": {
        "Chennai Super Kings": {
            "captain": "RD Gaikwad",
            "predicted_xi": ["RD Gaikwad", "DP Conway", "R Ravindra", "S Dube", "DJ Hooda", "RA Jadeja", "MS Dhoni", "SM Curran", "R Ashwin", "Noor Ahmad", "M Pathirana"],
            "squad": ["RD Gaikwad", "DP Conway", "R Ravindra", "S Dube", "DJ Hooda", "RA Jadeja", "MS Dhoni", "SM Curran", "R Ashwin", "Noor Ahmad", "M Pathirana", "RA Tripathi", "KK Ahmed", "V Shankar", "M Choudhary", "A Kamboj", "N Ellis", "S Gopal", "Kamlesh Nagarkoti", "Shaik Rasheed", "Gurjapneet Singh", "Jamie Overton"],
            "impact_subs": ["KK Ahmed", "RA Tripathi", "V Shankar", "M Choudhary"]
        },
        "Mumbai Indians": {
            "captain": "HH Pandya",
            "predicted_xi": ["RG Sharma", "WG Jacks", "Tilak Varma", "SA Yadav", "HH Pandya", "Naman Dhir", "Robin Minz", "MJ Santner", "DL Chahar", "TA Boult", "JJ Bumrah"],
            "squad": ["RG Sharma", "WG Jacks", "Tilak Varma", "SA Yadav", "HH Pandya", "Naman Dhir", "Robin Minz", "MJ Santner", "DL Chahar", "TA Boult", "JJ Bumrah", "KV Sharma", "RJW Topley", "Arjun Tendulkar", "Ashwani Kumar", "Lizaad Williams", "Corbin Bosch", "Raj Angad Bawa", "Ryan Rickelton", "Bevon Jacobs"],
            "impact_subs": ["DL Chahar", "KV Sharma", "Robin Minz", "WG Jacks"]
        },
        "Royal Challengers Bengaluru": {
            "captain": "RM Patidar",
            "predicted_xi": ["V Kohli", "PD Salt", "RM Patidar", "LS Livingstone", "JM Sharma", "TH David", "KH Pandya", "B Kumar", "Swapnil Singh", "Yash Dayal", "JR Hazlewood"],
            "squad": ["V Kohli", "PD Salt", "RM Patidar", "LS Livingstone", "JM Sharma", "TH David", "KH Pandya", "B Kumar", "Swapnil Singh", "JR Hazlewood", "Yash Dayal", "D Padikkal", "Rasikh Salam", "Suyash Sharma", "L Ngidi", "N Thushara", "Jacob Bethell", "Manoj Bhandage", "Swastik Chhikara", "R Shepherd", "Abhinandan Singh", "Mohit Rathee"],
            "impact_subs": ["D Padikkal", "Suyash Sharma", "Rasikh Salam", "Swapnil Singh"]
        },
        "Kolkata Knight Riders": {
            "captain": "AM Rahane",
            "predicted_xi": ["Q de Kock", "SP Narine", "AM Rahane", "VR Iyer", "RK Singh", "AD Russell", "Ramandeep Singh", "AS Roy", "Harshit Rana", "A Nortje", "CV Varun"],
            "squad": ["Q de Kock", "SP Narine", "AM Rahane", "VR Iyer", "RK Singh", "AD Russell", "Ramandeep Singh", "AS Roy", "Harshit Rana", "A Nortje", "CV Varun", "Rahmanullah Gurbaz", "VG Arora", "M Markande", "R Powell", "MK Pandey", "Moeen Ali", "Umran Malik", "Spencer Johnson", "A Raghuvanshi", "Lallu Yadav"],
            "impact_subs": ["VG Arora", "A Raghuvanshi", "M Markande", "Rahmanullah Gurbaz"]
        },
        "Sunrisers Hyderabad": {
            "captain": "PJ Cummins",
            "predicted_xi": ["TM Head", "Abhishek Sharma", "Ishan Kishan", "Nithish Kumar Reddy", "H Klaasen", "A Manohar", "PJ Cummins", "HV Patel", "Mohammed Shami", "RD Chahar", "A Zampa"],
            "squad": ["TM Head", "Abhishek Sharma", "Ishan Kishan", "Nithish Kumar Reddy", "H Klaasen", "A Manohar", "PJ Cummins", "HV Patel", "Mohammed Shami", "RD Chahar", "A Zampa", "Atharva Taide", "JD Unadkat", "Simarjeet Singh", "Sachin Baby", "Bryce Street", "Zeeshan Ansari", "Wiaan Mulder"],
            "impact_subs": ["Atharva Taide", "Simarjeet Singh", "JD Unadkat", "A Manohar"]
        },
        "Delhi Capitals": {
            "captain": "AR Patel",
            "predicted_xi": ["KL Rahul", "J Fraser-McGurk", "Abishek Porel", "F du Plessis", "T Stubbs", "AR Patel", "Ashutosh Sharma", "MA Starc", "Kuldeep Yadav", "Mukesh Kumar", "T Natarajan"],
            "squad": ["KL Rahul", "J Fraser-McGurk", "Abishek Porel", "F du Plessis", "T Stubbs", "AR Patel", "Ashutosh Sharma", "MA Starc", "Kuldeep Yadav", "Mukesh Kumar", "T Natarajan", "Harry Brook", "KK Nair", "Sameer Rizvi", "MM Sharma", "D Ferreira", "DG Nalkande", "Dushmantha Chameera", "Vipraj Nigam"],
            "impact_subs": ["MM Sharma", "KK Nair", "Sameer Rizvi", "T Natarajan"]
        },
        "Punjab Kings": {
            "captain": "SS Iyer",
            "predicted_xi": ["P Simran Singh", "SS Iyer", "Shashank Singh", "GJ Maxwell", "MP Stoinis", "N Wadhera", "Azmatullah Omarzai", "M Jansen", "Arshdeep Singh", "YS Chahal", "LH Ferguson"],
            "squad": ["P Simran Singh", "SS Iyer", "Shashank Singh", "GJ Maxwell", "MP Stoinis", "N Wadhera", "Azmatullah Omarzai", "M Jansen", "Arshdeep Singh", "YS Chahal", "LH Ferguson", "Xavier Bartlett", "Harpreet Brar", "Vyshak Vijaykumar", "Yash Thakur", "Josh Inglis", "Vishnu Vinod", "Harpreet Singh", "Aaron Hardie", "Kulwant Khejroliya", "Pravin Dubey"],
            "impact_subs": ["Harpreet Brar", "N Wadhera", "Yash Thakur", "Vyshak Vijaykumar"]
        },
        "Rajasthan Royals": {
            "captain": "SV Samson",
            "predicted_xi": ["YBK Jaiswal", "SV Samson", "N Rana", "R Parag", "Dhruv Jurel", "SO Hetmyer", "PWH de Silva", "JC Archer", "M Theekshana", "Sandeep Sharma", "TU Deshpande"],
            "squad": ["YBK Jaiswal", "SV Samson", "N Rana", "R Parag", "Dhruv Jurel", "SO Hetmyer", "PWH de Silva", "JC Archer", "M Theekshana", "Sandeep Sharma", "TU Deshpande", "Fazalhaq Farooqi", "Shubham Dubey", "Kumar Kartikeya", "Akash Madhwal", "Kunal Singh Rathore", "Vaibhav Suryavanshi", "Ashok Sharma", "Yudhvir Singh Charak"],
            "impact_subs": ["Shubham Dubey", "Fazalhaq Farooqi", "Akash Madhwal", "Kumar Kartikeya"]
        },
        "Lucknow Super Giants": {
            "captain": "RR Pant",
            "predicted_xi": ["AK Markram", "MR Marsh", "RR Pant", "N Pooran", "A Badoni", "DA Miller", "Abdul Samad", "Shahbaz Ahmed", "R Bishnoi", "Avesh Khan", "Akash Deep"],
            "squad": ["AK Markram", "MR Marsh", "RR Pant", "N Pooran", "A Badoni", "DA Miller", "Abdul Samad", "Shahbaz Ahmed", "R Bishnoi", "Avesh Khan", "Akash Deep", "Mohsin Khan", "Mayank Yadav", "SN Thakur", "Shamar Joseph", "Matthew Breetzke", "Arshin Kulkarni", "M Siddharth", "Digvesh Rathi", "Aryan Juyal", "Prince Yadav"],
            "impact_subs": ["Mayank Yadav", "Mohsin Khan", "Abdul Samad", "SN Thakur"]
        },
        "Gujarat Titans": {
            "captain": "Shubman Gill",
            "predicted_xi": ["Shubman Gill", "JC Buttler", "B Sai Sudharsan", "M Shahrukh Khan", "GD Phillips", "Washington Sundar", "R Tewatia", "Rashid Khan", "K Rabada", "Mohammed Siraj", "R Sai Kishore"],
            "squad": ["Shubman Gill", "JC Buttler", "B Sai Sudharsan", "M Shahrukh Khan", "GD Phillips", "Washington Sundar", "R Tewatia", "Rashid Khan", "K Rabada", "Mohammed Siraj", "R Sai Kishore", "G Coetzee", "Ishant Sharma", "MK Lomror", "Nishant Sindhu", "Arshad Khan", "Gurnoor Brar", "Kumar Kushagra", "Karim Janat", "A Rawat"],
            "impact_subs": ["MK Lomror", "Ishant Sharma", "G Coetzee", "R Sai Kishore"]
        }
    }
}

# Confirmed moves after the 2025 season. Everything else carries over from 2025.
TRANSFERS_2026 = [
    {"player": "RA Jadeja", "from": "Chennai Super Kings", "to": "Rajasthan Royals", "type": "trade"},
    {"player": "SM Curran", "from": "Chennai Super Kings", "to": "Rajasthan Royals", "type": "trade"},
    {"player": "SV Samson", "from": "Rajasthan Royals", "to": "Chennai Super Kings", "type": "trade"},
    {"player": "VR Iyer", "from": "Kolkata Knight Riders", "to": "Royal Challengers Bengaluru", "type": "auction_purchase"},
    {"player": "Jacob Duffy", "from": None, "to": "Royal Challengers Bengaluru", "type": "auction_purchase"},
]

# Line-ups and captains that change because of those moves. Other teams keep their 2025 values.
CHANGES_2026 = {
    "Chennai Super Kings": {
        "predicted_xi": ["RD Gaikwad", "DP Conway", "SV Samson", "R Ravindra", "S Dube", "DJ Hooda", "MS Dhoni", "R Ashwin", "Noor Ahmad", "KK Ahmed", "M Pathirana"],
        "impact_subs": ["A Kamboj", "RA Tripathi", "V Shankar", "M Choudhary"],
    },
    "Rajasthan Royals": {
        "captain": "R Parag",
        "predicted_xi": ["YBK Jaiswal", "N Rana", "R Parag", "Dhruv Jurel", "SO Hetmyer", "RA Jadeja", "PWH de Silva", "JC Archer", "M Theekshana", "Sandeep Sharma", "TU Deshpande"],
        "impact_subs": ["SM Curran", "Shubham Dubey", "Fazalhaq Farooqi", "Akash Madhwal"],
    },
    "Royal Challengers Bengaluru": {
        "predicted_xi": ["V Kohli", "PD Salt", "RM Patidar", "VR Iyer", "LS Livingstone", "JM Sharma", "TH David", "KH Pandya", "B Kumar", "Swapnil Singh", "JR Hazlewood"],
    },
    "Kolkata Knight Riders": {
        "predicted_xi": ["Q de Kock", "SP Narine", "AM Rahane", "A Raghuvanshi", "RK Singh", "AD Russell", "Ramandeep Singh", "AS Roy", "Harshit Rana", "A Nortje", "CV Varun"],
        "impact_subs": ["VG Arora", "MK Pandey", "M Markande", "Rahmanullah Gurbaz"],
    },
}


def build_2026_rosters() -> dict:
    rosters = copy.deepcopy(ROSTERS_2025)
    rosters["metadata"] = {
        "season": "2026",
        "cycle": "2025-2027 Mega-Auction Cycle",
        "source": "2025 auction squads + IPL trade announcement (15 Nov 2025) and 2026 auction moves in TRANSFERS_2026",
        "source_date": "2025-11-15",
        "verification_status": "partial",
        "note": "Only the moves in TRANSFERS_2026 are confirmed. Other 2026 retentions, releases and auction buys are not applied yet.",
    }
    for move in TRANSFERS_2026:
        if move["from"]:
            rosters["teams"][move["from"]]["squad"].remove(move["player"])
        rosters["teams"][move["to"]]["squad"].append(move["player"])
    for team, changes in CHANGES_2026.items():
        rosters["teams"][team].update(copy.deepcopy(changes))
    return rosters


ROSTERS_2026 = build_2026_rosters()

# 2024 Historical Rosters (Where Siraj played for RCB, Pant for DC, Shreyas for KKR, Rahul for LSG)
ROSTERS_2024 = {
    "metadata": {
        "season": "2024",
        "cycle": "2024 Season (Pre-Mega Auction)",
        "source": "Official BCCI IPL 2024 Playing Records",
        "source_date": "2024-05-26",
        "verification_status": "verified"
    },
    "teams": {
        "Royal Challengers Bengaluru": {
            "captain": "F du Plessis",
            "predicted_xi": ["V Kohli", "F du Plessis", "RM Patidar", "GJ Maxwell", "C Green", "KD Karthik", "MK Lomror", "Swapnil Singh", "KV Sharma", "Mohammed Siraj", "Yash Dayal"],
            "squad": ["V Kohli", "F du Plessis", "RM Patidar", "GJ Maxwell", "C Green", "KD Karthik", "MK Lomror", "Swapnil Singh", "KV Sharma", "Mohammed Siraj", "Yash Dayal", "LH Ferguson", "AS Joseph", "RJW Topley", "Vyshak Vijaykumar", "Manoj Bhandage", "Himanshu Sharma", "Suyash Prabhudessai", "Anuj Rawat"],
            "impact_subs": ["MK Lomror", "Swapnil Singh", "Vyshak Vijaykumar"]
        },
        "Gujarat Titans": {
            "captain": "Shubman Gill",
            "predicted_xi": ["Shubman Gill", "WP Saha", "B Sai Sudharsan", "DA Miller", "A Manohar", "R Tewatia", "M Shahrukh Khan", "Rashid Khan", "Noor Ahmad", "MM Sharma", "UT Yadav"],
            "squad": ["Shubman Gill", "WP Saha", "B Sai Sudharsan", "DA Miller", "A Manohar", "R Tewatia", "M Shahrukh Khan", "Rashid Khan", "Noor Ahmad", "MM Sharma", "UT Yadav", "Spencer Johnson", "Sandip Warrier", "J Little", "BR Sharath", "MS Wade"],
            "impact_subs": ["MM Sharma", "Sandip Warrier", "M Shahrukh Khan"]
        },
        "Chennai Super Kings": {
            "captain": "RD Gaikwad",
            "predicted_xi": ["RD Gaikwad", "R Ravindra", "AM Rahane", "S Dube", "DJ Mitchell", "RA Jadeja", "MS Dhoni", "MM Ali", "SN Thakur", "TU Deshpande", "M Pathirana"],
            "squad": ["RD Gaikwad", "R Ravindra", "AM Rahane", "S Dube", "DJ Mitchell", "RA Jadeja", "MS Dhoni", "MM Ali", "SN Thakur", "TU Deshpande", "M Pathirana", "DL Chahar", "Mustafizur Rahman", "Simarjeet Singh", "RS Hangargekar", "Sameer Rizvi", "Shaik Rasheed"],
            "impact_subs": ["Simarjeet Singh", "Sameer Rizvi", "TU Deshpande"]
        },
        "Delhi Capitals": {
            "captain": "RR Pant",
            "predicted_xi": ["J Fraser-McGurk", "Abishek Porel", "SD Hope", "RR Pant", "T Stubbs", "AR Patel", "Kumar Kushagra", "Kuldeep Yadav", "Rasikh Salam", "Mukesh Kumar", "KK Ahmed"],
            "squad": ["J Fraser-McGurk", "Abishek Porel", "SD Hope", "RR Pant", "T Stubbs", "AR Patel", "Kumar Kushagra", "Kuldeep Yadav", "Rasikh Salam", "Mukesh Kumar", "KK Ahmed", "DA Warner", "I Sharma", "A Nortje", "Lalit Yadav", "P Dubey", "Sumit Kumar"],
            "impact_subs": ["Rasikh Salam", "Mukesh Kumar", "Kumar Kushagra"]
        },
        "Kolkata Knight Riders": {
            "captain": "SS Iyer",
            "predicted_xi": ["PD Salt", "SP Narine", "VR Iyer", "SS Iyer", "AD Russell", "RK Singh", "Ramandeep Singh", "Mitchell Starc", "Harshit Rana", "VG Arora", "CV Varun"],
            "squad": ["PD Salt", "SP Narine", "VR Iyer", "SS Iyer", "AD Russell", "RK Singh", "Ramandeep Singh", "Mitchell Starc", "Harshit Rana", "VG Arora", "CV Varun", "Rahmanullah Gurbaz", "AS Roy", "SE Rutherford", "Suyash Sharma", "Sakib Hussain", "KS Bharat"],
            "impact_subs": ["VG Arora", "Suyash Sharma", "AS Roy"]
        },
        "Lucknow Super Giants": {
            "captain": "KL Rahul",
            "predicted_xi": ["KL Rahul", "Q de Kock", "MP Stoinis", "N Pooran", "DJ Hooda", "A Badoni", "KH Pandya", "R Bishnoi", "Naveen-ul-Haq", "Mohsin Khan", "Yash Thakur"],
            "squad": ["KL Rahul", "Q de Kock", "MP Stoinis", "N Pooran", "DJ Hooda", "A Badoni", "KH Pandya", "R Bishnoi", "Naveen-ul-Haq", "Mohsin Khan", "Yash Thakur", "Mayank Yadav", "D Padikkal", "Shamar Joseph", "M Siddharth", "K Gowtham", "A Turner"],
            "impact_subs": ["Yash Thakur", "M Siddharth", "A Badoni"]
        },
        "Rajasthan Royals": {
            "captain": "SV Samson",
            "predicted_xi": ["YBK Jaiswal", "JC Buttler", "SV Samson", "R Parag", "Dhruv Jurel", "SO Hetmyer", "R Powell", "R Ashwin", "TA Boult", "Avesh Khan", "YS Chahal"],
            "squad": ["YBK Jaiswal", "JC Buttler", "SV Samson", "R Parag", "Dhruv Jurel", "SO Hetmyer", "R Powell", "R Ashwin", "TA Boult", "Avesh Khan", "YS Chahal", "Sandeep Sharma", "N Burger", "TK Cadmore", "Shubham Dubey", "Navdeep Saini", "Kunal Rathore"],
            "impact_subs": ["Sandeep Sharma", "Shubham Dubey", "N Burger"]
        },
        "Mumbai Indians": {
            "captain": "HH Pandya",
            "predicted_xi": ["RG Sharma", "Ishan Kishan", "SA Yadav", "Tilak Varma", "HH Pandya", "TH David", "N Wadhera", "Naman Dhir", "G Coetzee", "PP Chawla", "JJ Bumrah"],
            "squad": ["RG Sharma", "Ishan Kishan", "SA Yadav", "Tilak Varma", "HH Pandya", "TH David", "N Wadhera", "Naman Dhir", "G Coetzee", "PP Chawla", "JJ Bumrah", "Akash Madhwal", "L Wood", "K Kartikeya", "R Shepherd", "KW Wood", "Shams Mulani"],
            "impact_subs": ["N Wadhera", "Akash Madhwal", "Naman Dhir"]
        },
        "Punjab Kings": {
            "captain": "SM Curran",
            "predicted_xi": ["P Simran Singh", "JM Bairstow", "RR Rossouw", "SM Curran", "Jitesh Sharma", "Shashank Singh", "Ashutosh Sharma", "Harpreet Brar", "HV Patel", "K Rabada", "Arshdeep Singh"],
            "squad": ["P Simran Singh", "JM Bairstow", "RR Rossouw", "SM Curran", "Jitesh Sharma", "Shashank Singh", "Ashutosh Sharma", "Harpreet Brar", "HV Patel", "K Rabada", "Arshdeep Singh", "RD Chahar", "LS Livingstone", "R Dhawan", "Vidwath Kaverappa", "Nathan Ellis", "Atharva Taide"],
            "impact_subs": ["Ashutosh Sharma", "RD Chahar", "Harpreet Brar"]
        },
        "Sunrisers Hyderabad": {
            "captain": "PJ Cummins",
            "predicted_xi": ["TM Head", "Abhishek Sharma", "RA Tripathi", "AK Markram", "H Klaasen", "Nithish Kumar Reddy", "Shahbaz Ahmed", "Abdul Samad", "PJ Cummins", "B Kumar", "T Natarajan"],
            "squad": ["TM Head", "Abhishek Sharma", "RA Tripathi", "AK Markram", "H Klaasen", "Nithish Kumar Reddy", "Shahbaz Ahmed", "Abdul Samad", "PJ Cummins", "B Kumar", "T Natarajan", "Mayank Agarwal", "Umran Malik", "W Hasaranga", "G Phillips", "J Subramanyan", "Fazalhaq Farooqi"],
            "impact_subs": ["Shahbaz Ahmed", "T Natarajan", "Mayank Agarwal"]
        }
    }
}

AUTHORITATIVE_ROSTERS = {
    "2026": ROSTERS_2026,
    "2025": ROSTERS_2025,
    "2024": ROSTERS_2024,
}

# ═════════════════════════════════════════════════════════════════════════════
# 2. CONTROLLED ROSTER OVERRIDES (Audit-logged)
# ═════════════════════════════════════════════════════════════════════════════

CONTROLLED_OVERRIDES = [
    {
        "override_id": "OVR_2026_VR_IYER_RCB",
        "player_id": "P_VENKATESH_IYER",
        "canonical_name": "Venkatesh Iyer",
        "season": "2026",
        "action": "assign",
        "target_team": "Royal Challengers Bengaluru",
        "reason": "User-requested 2026 squad alignment for Venkatesh Iyer at RCB",
        "source": "manual_user_specification",
        "source_date": "2026-10-27",
        "verified_by": "CricketIQ Engineering"
    },
    {
        "override_id": "OVR_2026_DUFFY_RCB",
        "player_id": "P_JACOB_DUFFY",
        "canonical_name": "Jacob Duffy",
        "season": "2026",
        "action": "assign",
        "target_team": "Royal Challengers Bengaluru",
        "reason": "Overseas fast bowling reinforcement recruited by RCB",
        "source": "official_squad_inclusion",
        "source_date": "2026-10-27",
        "verified_by": "CricketIQ Engineering"
    }
]

def generate_membership_csv(rosters_by_season, output_path: Path):
    rows = []
    seen = set()

    for season, data in rosters_by_season.items():
        meta = data.get("metadata", {})
        source = meta.get("source", "official_ipl_roster")
        sdate = meta.get("source_date", "2024-11-25")
        
        for team_name, team_data in data["teams"].items():
            team_id = TEAM_IDS.get(team_name, team_name[:3].upper())
            squad = team_data.get("squad", [])
            
            for player_raw in squad:
                identity = GLOBAL_PLAYER_REGISTRY.resolve(player_raw)
                pid = identity.player_id
                cname = identity.canonical_name
                
                # Membership key
                mkey = (pid, team_id, season)
                if mkey in seen:
                    continue
                seen.add(mkey)
                
                mtype = "retained" if season == "2024" else "auction_purchase"
                if season == "2026":
                    mtype = next((m["type"] for m in TRANSFERS_2026 if m["player"] == player_raw), mtype)
                
                rows.append({
                    "player_id": pid,
                    "canonical_player_name": cname,
                    "team_id": team_id,
                    "team_name": team_name,
                    "season": season,
                    "membership_start_date": f"{season}-01-01",
                    "membership_end_date": f"{season}-12-31",
                    "membership_type": mtype,
                    "source": source,
                    "source_date": sdate,
                    "verification_status": meta.get("verification_status", "verified")
                })

    fieldnames = [
        "player_id", "canonical_player_name", "team_id", "team_name", "season",
        "membership_start_date", "membership_end_date", "membership_type",
        "source", "source_date", "verification_status"
    ]
    
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[OK] Wrote {len(rows)} membership records to {output_path}")

def main():
    data_dir = BASE_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Save authoritative rosters JSON
    roster_json_path = data_dir / "authoritative_rosters.json"
    with open(roster_json_path, "w", encoding="utf-8") as f:
        json.dump(AUTHORITATIVE_ROSTERS, f, indent=2)
    print(f"[OK] Wrote authoritative rosters to {roster_json_path}")

    # Save controlled overrides JSON
    override_json_path = data_dir / "roster_overrides.json"
    with open(override_json_path, "w", encoding="utf-8") as f:
        json.dump(CONTROLLED_OVERRIDES, f, indent=2)
    print(f"[OK] Wrote overrides to {override_json_path}")

    # Generate canonical squad memberships CSV
    membership_csv_path = data_dir / "squad_memberships.csv"
    generate_membership_csv(AUTHORITATIVE_ROSTERS, membership_csv_path)

if __name__ == "__main__":
    main()
