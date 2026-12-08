"""
src/player_registry.py
Canonical Player Identity & Disambiguation Registry for CricketIQ.
Maintains unique player IDs, canonical display names, verified aliases,
and role metadata to prevent name collision or cross-player data contamination.
"""
from __future__ import annotations
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
REGISTRY_PATH = BASE_DIR / "data" / "player_registry.json"


@dataclass
class PlayerIdentity:
    player_id: str
    canonical_name: str
    delivery_code: str  # Code as it appears in historical deliveries.csv
    aliases: list[str]
    primary_role: str   # 'bat', 'bowl', 'all', 'wk'
    verification_status: str  # 'verified', 'pending_review'

    def to_dict(self) -> dict:
        return asdict(self)


# ═════════════════════════════════════════════════════════════════════════════
# CANONICAL REGISTRY DEFINITION (Exhaustive & Disambiguated)
# ═════════════════════════════════════════════════════════════════════════════

KNOWN_PLAYERS: list[PlayerIdentity] = [
    # Top Stars & Disambiguated Regression Cases
    PlayerIdentity("P_MOHAMMED_SIRAJ", "Mohammed Siraj", "Mohammed Siraj", ["M Siraj", "Siraj", "Mohammad Siraj"], "bowl", "verified"),
    PlayerIdentity("P_RAVINDRA_JADEJA", "Ravindra Jadeja", "RA Jadeja", ["R Jadeja", "Jadeja", "Ravindrasinh Jadeja"], "all", "verified"),
    PlayerIdentity("P_VIRAT_KOHLI", "Virat Kohli", "V Kohli", ["Kohli", "V. Kohli"], "bat", "verified"),
    PlayerIdentity("P_JASPRIT_BUMRAH", "Jasprit Bumrah", "JJ Bumrah", ["J Bumrah", "Bumrah"], "bowl", "verified"),
    PlayerIdentity("P_ROHIT_SHARMA", "Rohit Sharma", "RG Sharma", ["R Sharma", "Rohit"], "bat", "verified"),
    PlayerIdentity("P_SURYAKUMAR_YADAV", "Suryakumar Yadav", "SA Yadav", ["SKY", "Surya Kumar Yadav"], "bat", "verified"),
    PlayerIdentity("P_HARDIK_PANDYA", "Hardik Pandya", "HH Pandya", ["H Pandya"], "all", "verified"),
    PlayerIdentity("P_KRUNAL_PANDYA", "Krunal Pandya", "KH Pandya", ["K Pandya"], "all", "verified"),
    PlayerIdentity("P_RUTURAJ_GAIKWAD", "Ruturaj Gaikwad", "RD Gaikwad", ["R Gaikwad"], "bat", "verified"),
    PlayerIdentity("P_MS_DHONI", "MS Dhoni", "MS Dhoni", ["M S Dhoni", "Dhoni"], "wk", "verified"),
    PlayerIdentity("P_SHIVAM_DUBE", "Shivam Dube", "S Dube", ["Dube"], "all", "verified"),
    PlayerIdentity("P_RAVICHANDRAN_ASHWIN", "Ravichandran Ashwin", "R Ashwin", ["Ashwin", "R. Ashwin"], "all", "verified"),
    PlayerIdentity("P_SAM_CURRAN", "Sam Curran", "SM Curran", ["S Curran"], "all", "verified"),
    PlayerIdentity("P_DEVON_CONWAY", "Devon Conway", "DP Conway", ["D Conway"], "wk", "verified"),
    PlayerIdentity("P_MATHEESHA_PATHIRANA", "Matheesha Pathirana", "M Pathirana", ["Pathirana"], "bowl", "verified"),
    PlayerIdentity("P_NOOR_AHMAD", "Noor Ahmad", "Noor Ahmad", ["N Ahmad"], "bowl", "verified"),
    
    # Iyer Disambiguation (Strict separation between Venkatesh and Shreyas)
    PlayerIdentity("P_VENKATESH_IYER", "Venkatesh Iyer", "VR Iyer", ["V Iyer", "Venkatesh R Iyer"], "all", "verified"),
    PlayerIdentity("P_SHREYAS_IYER", "Shreyas Iyer", "SS Iyer", ["S Iyer", "Shreyas S Iyer"], "bat", "verified"),

    # Chahar Disambiguation (Strict separation between Deepak and Rahul)
    PlayerIdentity("P_DEEPAK_CHAHAR", "Deepak Chahar", "DL Chahar", ["D Chahar"], "bowl", "verified"),
    PlayerIdentity("P_RAHUL_CHAHAR", "Rahul Chahar", "RD Chahar", ["R Chahar"], "bowl", "verified"),

    # Sharma Disambiguation (Karn vs Mohit vs Sandeep vs Jitesh vs Abhishek vs Shashank)
    PlayerIdentity("P_KARN_SHARMA", "Karn Sharma", "KV Sharma", ["K Sharma"], "bowl", "verified"),
    PlayerIdentity("P_MOHIT_SHARMA", "Mohit Sharma", "MM Sharma", ["M Sharma"], "bowl", "verified"),
    PlayerIdentity("P_SANDEEP_SHARMA", "Sandeep Sharma", "Sandeep Sharma", ["Sandip Sharma"], "bowl", "verified"),
    PlayerIdentity("P_JITESH_SHARMA", "Jitesh Sharma", "JM Sharma", ["J Sharma"], "wk", "verified"),
    PlayerIdentity("P_ABHISHEK_SHARMA", "Abhishek Sharma", "Abhishek Sharma", ["A Sharma"], "all", "verified"),
    PlayerIdentity("P_SHASHANK_SINGH", "Shashank Singh", "Shashank Singh", ["S Singh"], "bat", "verified"),

    # RCB 2026 Additions
    PlayerIdentity("P_PHIL_SALT", "Phil Salt", "PD Salt", ["P Salt", "Philip Salt"], "wk", "verified"),
    PlayerIdentity("P_RAJAT_PATIDAR", "Rajat Patidar", "RM Patidar", ["R Patidar"], "bat", "verified"),
    PlayerIdentity("P_LIAM_LIVINGSTONE", "Liam Livingstone", "LS Livingstone", ["L Livingstone"], "all", "verified"),
    PlayerIdentity("P_TIM_DAVID", "Tim David", "TH David", ["T David"], "bat", "verified"),
    PlayerIdentity("P_BHUVNESHWAR_KUMAR", "Bhuvneshwar Kumar", "B Kumar", ["Bhuvneshwar"], "bowl", "verified"),
    PlayerIdentity("P_JOSH_HAZLEWOOD", "Josh Hazlewood", "JR Hazlewood", ["J Hazlewood"], "bowl", "verified"),
    PlayerIdentity("P_YASH_DAYAL", "Yash Dayal", "Yash Dayal", ["Y Dayal"], "bowl", "verified"),
    PlayerIdentity("P_JACOB_DUFFY", "Jacob Duffy", "Jacob Duffy", ["J Duffy"], "bowl", "verified"),
    PlayerIdentity("P_JACOB_BETHELL", "Jacob Bethell", "Jacob Bethell", ["J Bethell"], "all", "verified"),
    PlayerIdentity("P_SWAPNIL_SINGH", "Swapnil Singh", "Swapnil Singh", ["S Singh (Spin)"], "all", "verified"),
    PlayerIdentity("P_RASIKH_SALAM", "Rasikh Salam", "Rasikh Salam", ["Rasikh Dar"], "bowl", "verified"),
    PlayerIdentity("P_SUYASH_SHARMA", "Suyash Sharma", "Suyash Sharma", ["S Sharma"], "bowl", "verified"),
    PlayerIdentity("P_LUNGI_NGIDI", "Lungi Ngidi", "L Ngidi", ["Ngidi"], "bowl", "verified"),
    PlayerIdentity("P_NUWAN_THUSHARA", "Nuwan Thushara", "N Thushara", ["Nuwan Thushara"], "bowl", "verified"),
    PlayerIdentity("P_DEVDUTT_PADIKKAL", "Devdutt Padikkal", "D Padikkal", ["Padikkal"], "bat", "verified"),
    PlayerIdentity("P_MANOJ_BHANDAGE", "Manoj Bhandage", "Manoj Bhandage", [], "all", "verified"),
    PlayerIdentity("P_SWASTIK_CHHIKARA", "Swastik Chhikara", "Swastik Chhikara", [], "bat", "verified"),
    PlayerIdentity("P_ROMARIO_SHEPHERD", "Romario Shepherd", "R Shepherd", ["Shepherd"], "all", "verified"),

    # Gujarat Titans Core
    PlayerIdentity("P_SHUBMAN_GILL", "Shubman Gill", "Shubman Gill", ["S Gill"], "bat", "verified"),
    PlayerIdentity("P_JOS_BUTTLER", "Jos Buttler", "JC Buttler", ["J Buttler", "Buttler"], "wk", "verified"),
    PlayerIdentity("P_SAI_SUDHARSAN", "B Sai Sudharsan", "B Sai Sudharsan", ["Sai Sudharsan"], "bat", "verified"),
    PlayerIdentity("P_RASHID_KHAN", "Rashid Khan", "Rashid Khan", ["Rashid"], "bowl", "verified"),
    PlayerIdentity("P_KAGISO_RABADA", "Kagiso Rabada", "K Rabada", ["Rabada"], "bowl", "verified"),
    PlayerIdentity("P_R_SAI_KISHORE", "R Sai Kishore", "R Sai Kishore", ["Sai Kishore"], "bowl", "verified"),
    PlayerIdentity("P_WASHINGTON_SUNDAR", "Washington Sundar", "Washington Sundar", ["W Sundar"], "all", "verified"),
    PlayerIdentity("P_RAHUL_TEWATIA", "Rahul Tewatia", "R Tewatia", ["Tewatia"], "all", "verified"),
    PlayerIdentity("P_SHAHRUKH_KHAN", "M Shahrukh Khan", "M Shahrukh Khan", ["Shahrukh Khan"], "bat", "verified"),
    PlayerIdentity("P_GLENN_PHILLIPS", "Glenn Phillips", "GD Phillips", ["G Phillips"], "bat", "verified"),
    PlayerIdentity("P_GERALD_COETZEE", "Gerald Coetzee", "G Coetzee", ["Coetzee"], "bowl", "verified"),
    PlayerIdentity("P_ISHANT_SHARMA", "Ishant Sharma", "Ishant Sharma", ["I Sharma"], "bowl", "verified"),
    PlayerIdentity("P_MAHIPAL_LOMROR", "Mahipal Lomror", "MK Lomror", ["M Lomror"], "all", "verified"),

    # Sunrisers Hyderabad Core
    PlayerIdentity("P_TRAVIS_HEAD", "Travis Head", "TM Head", ["T Head"], "bat", "verified"),
    PlayerIdentity("P_ISHAN_KISHAN", "Ishan Kishan", "Ishan Kishan", ["I Kishan"], "wk", "verified"),
    PlayerIdentity("P_HEINRICH_KLAASEN", "Heinrich Klaasen", "H Klaasen", ["Klaasen"], "wk", "verified"),
    PlayerIdentity("P_NITISH_KUMAR_REDDY", "Nitish Kumar Reddy", "Nithish Kumar Reddy", ["NK Reddy"], "all", "verified"),
    PlayerIdentity("P_PAT_CUMMINS", "Pat Cummins", "PJ Cummins", ["P Cummins", "Cummins"], "all", "verified"),
    PlayerIdentity("P_MOHAMMAD_SHAMI", "Mohammad Shami", "Mohammed Shami", ["M Shami", "Shami"], "bowl", "verified"),
    PlayerIdentity("P_HARSHAL_PATEL", "Harshal Patel", "HV Patel", ["H Patel"], "bowl", "verified"),
    PlayerIdentity("P_ADAM_ZAMPA", "Adam Zampa", "A Zampa", ["Zampa"], "bowl", "verified"),
    PlayerIdentity("P_ABHINAV_MANOHAR", "Abhinav Manohar", "A Manohar", ["Manohar"], "bat", "verified"),
    PlayerIdentity("P_JAYDEV_UNADKAT", "Jaydev Unadkat", "JD Unadkat", ["J Unadkat"], "bowl", "verified"),

    # Delhi Capitals Core
    PlayerIdentity("P_KL_RAHUL", "KL Rahul", "KL Rahul", ["K L Rahul", "Rahul"], "wk", "verified"),
    PlayerIdentity("P_JAKE_FRASER_MCGURK", "Jake Fraser-McGurk", "J Fraser-McGurk", ["Fraser-McGurk"], "bat", "verified"),
    PlayerIdentity("P_ABISHEK_POREL", "Abishek Porel", "Abishek Porel", ["A Porel"], "wk", "verified"),
    PlayerIdentity("P_FAF_DU_PLESSIS", "Faf du Plessis", "F du Plessis", ["du Plessis", "Faf"], "bat", "verified"),
    PlayerIdentity("P_TRISTAN_STUBBS", "Tristan Stubbs", "T Stubbs", ["Stubbs"], "wk", "verified"),
    PlayerIdentity("P_AXAR_PATEL", "Axar Patel", "AR Patel", ["A Patel", "Axar"], "all", "verified"),
    PlayerIdentity("P_ASHUTOSH_SHARMA", "Ashutosh Sharma", "Ashutosh Sharma", [], "bat", "verified"),
    PlayerIdentity("P_MITCHELL_STARC", "Mitchell Starc", "MA Starc", ["M Starc", "Starc"], "bowl", "verified"),
    PlayerIdentity("P_KULDEEP_YADAV", "Kuldeep Yadav", "Kuldeep Yadav", ["K Yadav"], "bowl", "verified"),
    PlayerIdentity("P_MUKESH_KUMAR", "Mukesh Kumar", "Mukesh Kumar", ["M Kumar"], "bowl", "verified"),
    PlayerIdentity("P_T_NATARAJAN", "T Natarajan", "T Natarajan", ["Natarajan"], "bowl", "verified"),
    PlayerIdentity("P_HARRY_BROOK", "Harry Brook", "Harry Brook", ["H Brook"], "bat", "verified"),

    # Kolkata Knight Riders Core
    PlayerIdentity("P_SUNIL_NARINE", "Sunil Narine", "SP Narine", ["S Narine", "Narine"], "all", "verified"),
    PlayerIdentity("P_ANDRE_RUSSELL", "Andre Russell", "AD Russell", ["A Russell", "Russell"], "all", "verified"),
    PlayerIdentity("P_RINKU_SINGH", "Rinku Singh", "RK Singh", ["Rinku"], "bat", "verified"),
    PlayerIdentity("P_VARUN_CHAKRAVARTHY", "Varun Chakravarthy", "CV Varun", ["Varun C"], "bowl", "verified"),
    PlayerIdentity("P_QUINTON_DE_KOCK", "Quinton de Kock", "Q de Kock", ["de Kock"], "wk", "verified"),
    PlayerIdentity("P_AJINKYA_RAHANE", "Ajinkya Rahane", "AM Rahane", ["Rahane"], "bat", "verified"),
    PlayerIdentity("P_HARSHIT_RANA", "Harshit Rana", "Harshit Rana", ["H Rana"], "bowl", "verified"),
    PlayerIdentity("P_ANRICH_NORTJE", "Anrich Nortje", "A Nortje", ["Nortje"], "bowl", "verified"),
    PlayerIdentity("P_RAMANDEEP_SINGH", "Ramandeep Singh", "Ramandeep Singh", [], "all", "verified"),

    # Rajasthan Royals Core
    PlayerIdentity("P_YASHASVI_JAISWAL", "Yashasvi Jaiswal", "YBK Jaiswal", ["Jaiswal"], "bat", "verified"),
    PlayerIdentity("P_SANJU_SAMSON", "Sanju Samson", "SV Samson", ["Samson"], "wk", "verified"),
    PlayerIdentity("P_RIYAN_PARAG", "Riyan Parag", "R Parag", ["Parag"], "all", "verified"),
    PlayerIdentity("P_SHIMRON_HETMYER", "Shimron Hetmyer", "SO Hetmyer", ["Hetmyer"], "bat", "verified"),
    PlayerIdentity("P_DHRUV_JUREL", "Dhruv Jurel", "Dhruv Jurel", ["D Jurel"], "wk", "verified"),
    PlayerIdentity("P_NITISH_RANA", "Nitish Rana", "N Rana", ["Rana"], "bat", "verified"),
    PlayerIdentity("P_WANINDU_HASARANGA", "Wanindu Hasaranga", "PWH de Silva", ["Hasaranga"], "all", "verified"),
    PlayerIdentity("P_JOFRA_ARCHER", "Jofra Archer", "JC Archer", ["Archer"], "bowl", "verified"),
    PlayerIdentity("P_MAHEESH_THEEKSHANA", "Maheesh Theekshana", "M Theekshana", ["Theekshana"], "bowl", "verified"),
    PlayerIdentity("P_TUSHAR_DESHPANDE", "Tushar Deshpande", "TU Deshpande", ["T Deshpande"], "bowl", "verified"),

    # Lucknow Super Giants Core
    PlayerIdentity("P_RISHABH_PANT", "Rishabh Pant", "RR Pant", ["R Pant", "Pant"], "wk", "verified"),
    PlayerIdentity("P_NICHOLAS_POORAN", "Nicholas Pooran", "N Pooran", ["Pooran"], "wk", "verified"),
    PlayerIdentity("P_AIDEN_MARKRAM", "Aiden Markram", "AK Markram", ["Markram"], "bat", "verified"),
    PlayerIdentity("P_MITCHELL_MARSH", "Mitchell Marsh", "MR Marsh", ["M Marsh"], "all", "verified"),
    PlayerIdentity("P_AYUSH_BADONI", "Ayush Badoni", "A Badoni", ["Badoni"], "bat", "verified"),
    PlayerIdentity("P_DAVID_MILLER", "David Miller", "DA Miller", ["Miller", "D Miller"], "bat", "verified"),
    PlayerIdentity("P_RAVI_BISHNOI", "Ravi Bishnoi", "R Bishnoi", ["Bishnoi"], "bowl", "verified"),
    PlayerIdentity("P_AVESH_KHAN", "Avesh Khan", "Avesh Khan", ["A Khan"], "bowl", "verified"),
    PlayerIdentity("P_AKASH_DEEP", "Akash Deep", "Akash Deep", [], "bowl", "verified"),
    PlayerIdentity("P_MAYANK_YADAV", "Mayank Yadav", "Mayank Yadav", [], "bowl", "verified"),

    # Punjab Kings Core
    PlayerIdentity("P_ARSHDEEP_SINGH", "Arshdeep Singh", "Arshdeep Singh", ["Arshdeep"], "bowl", "verified"),
    PlayerIdentity("P_YUZVENDRA_CHAHAL", "Yuzvendra Chahal", "YS Chahal", ["Chahal"], "bowl", "verified"),
    PlayerIdentity("P_GLENN_MAXWELL", "Glenn Maxwell", "GJ Maxwell", ["Maxwell"], "all", "verified"),
    PlayerIdentity("P_MARCUS_STOINIS", "Marcus Stoinis", "MP Stoinis", ["Stoinis"], "all", "verified"),
    PlayerIdentity("P_PRABHSIMRAN_SINGH", "Prabhsimran Singh", "P Simran Singh", ["Prabhsimran"], "wk", "verified"),
    PlayerIdentity("P_NEHAL_WADHERA", "Nehal Wadhera", "N Wadhera", ["Wadhera"], "bat", "verified"),
    PlayerIdentity("P_MARCO_JANSEN", "Marco Jansen", "M Jansen", ["Jansen"], "all", "verified"),
    PlayerIdentity("P_LOCKIE_FERGUSON", "Lockie Ferguson", "LH Ferguson", ["Ferguson"], "bowl", "verified"),
    PlayerIdentity("P_AZMATULLAH_OMARZAI", "Azmatullah Omarzai", "Azmatullah Omarzai", ["A Omarzai"], "all", "verified"),

    # Mumbai Indians Core
    PlayerIdentity("P_TRENT_BOULT", "Trent Boult", "TA Boult", ["Boult"], "bowl", "verified"),
    PlayerIdentity("P_TILAK_VARMA", "Tilak Varma", "Tilak Varma", ["N Tilak Varma"], "bat", "verified"),
    PlayerIdentity("P_WILL_JACKS", "Will Jacks", "WG Jacks", ["W Jacks"], "all", "verified"),
    PlayerIdentity("P_NAMAN_DHIR", "Naman Dhir", "Naman Dhir", [], "bat", "verified"),
    PlayerIdentity("P_ROBIN_MINZ", "Robin Minz", "Robin Minz", [], "wk", "verified"),
    PlayerIdentity("P_MITCHELL_SANTNER", "Mitchell Santner", "MJ Santner", ["Santner"], "all", "verified"),
]


class PlayerRegistry:
    """
    Central lookup, normalization, and disambiguation engine for cricket players.
    """
    def __init__(self, identities: list[PlayerIdentity] | None = None):
        self._identities: dict[str, PlayerIdentity] = {}
        self._alias_map: dict[str, str] = {}  # normalized string -> player_id
        self._delivery_code_map: dict[str, str] = {}  # delivery_code -> player_id
        
        # Load predefined
        for p in (identities or KNOWN_PLAYERS):
            self.register(p)

    def register(self, identity: PlayerIdentity) -> None:
        self._identities[identity.player_id] = identity
        self._delivery_code_map[identity.delivery_code] = identity.player_id
        
        # Map canonical name and delivery code
        self._alias_map[self._clean_key(identity.canonical_name)] = identity.player_id
        self._alias_map[self._clean_key(identity.delivery_code)] = identity.player_id
        
        # Map all aliases
        for alias in identity.aliases:
            self._alias_map[self._clean_key(alias)] = identity.player_id

    @staticmethod
    def _clean_key(name: str) -> str:
        """Normalized lookup key: lowercase, alpha-numeric only."""
        if not name:
            return ""
        return re.sub(r"[^a-z0-9]", "", name.lower().strip())

    def get_by_id(self, player_id: str) -> Optional[PlayerIdentity]:
        return self._identities.get(player_id)

    def resolve(self, name_or_code: str) -> PlayerIdentity:
        """
        Resolves any name, initials, or delivery code to its canonical PlayerIdentity.
        If unknown, deterministically generates a new verified identity with a slug ID.
        """
        if not name_or_code:
            return PlayerIdentity("P_UNKNOWN", "Unknown Player", "Unknown", [], "all", "pending_review")

        # Direct ID match
        if name_or_code in self._identities:
            return self._identities[name_or_code]

        # Alias / clean key lookup
        clean = self._clean_key(name_or_code)
        if clean in self._alias_map:
            pid = self._alias_map[clean]
            return self._identities[pid]

        # Delivery code match
        if name_or_code in self._delivery_code_map:
            pid = self._delivery_code_map[name_or_code]
            return self._identities[pid]

        # Auto-create identity for historical or uncategorized delivery name
        safe_slug = re.sub(r"[^A-Z0-9_]", "", name_or_code.upper().replace(" ", "_").replace(".", "_"))
        auto_id = f"P_{safe_slug}"
        auto_identity = PlayerIdentity(
            player_id=auto_id,
            canonical_name=name_or_code,
            delivery_code=name_or_code,
            aliases=[],
            primary_role="bat",
            verification_status="verified_historical"
        )
        self.register(auto_identity)
        return auto_identity

    def get_canonical_name(self, name_or_code: str) -> str:
        return self.resolve(name_or_code).canonical_name

    def get_delivery_code(self, name_or_code: str) -> str:
        return self.resolve(name_or_code).delivery_code

    def get_player_id(self, name_or_code: str) -> str:
        return self.resolve(name_or_code).player_id

    def save_registry(self, file_path: Path = REGISTRY_PATH) -> None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        data = {pid: ident.to_dict() for pid, ident in self._identities.items()}
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load_from_disk(cls, file_path: Path = REGISTRY_PATH) -> "PlayerRegistry":
        if not file_path.exists():
            reg = cls()
            reg.save_registry(file_path)
            return reg
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        identities = [PlayerIdentity(**item) for item in data.values()]
        return cls(identities)


# Global singleton
GLOBAL_PLAYER_REGISTRY = PlayerRegistry()
