from typing import List, Dict, Set, Any, Tuple
import re

class VisualQueryDecomposer:
    """
    Deterministic visual query decomposer and semantic expander.
    Decomposes natural language user queries into fine-grained visual facets:
    - Primary Entities & Objects (สิ่งที่มองเห็นในฉาก)
    - Physical Movements & Action Verbs (กริยาและการเคลื่อนไหวทางกายภาพ)
    - Spatial Scene & Context Attributes (บริบทแวดล้อมและเสื้อผ้า)
    - Cross-lingual Thai-to-English visual alignments for SigLIP 2.
    """

    def __init__(self):
        # Purely Visual & Action concept dictionary
        self.concept_dict: Dict[str, Dict[str, List[str]]] = {
            # Colors & Visual Appearance
            "สีเขียว": {"visual": ["green", "emerald", "green clothing", "green shirt"]},
            "เขียว": {"visual": ["green", "emerald", "green clothing"]},
            "สีแดง": {"visual": ["red", "crimson", "red clothing", "red shirt"]},
            "แดง": {"visual": ["red", "crimson", "red clothing"]},
            "สีน้ำตาล": {"visual": ["brown", "tan", "khaki", "brown shirt"]},
            "น้ำตาล": {"visual": ["brown", "tan", "khaki"]},
            "สีดำ": {"visual": ["black", "dark", "black clothing", "black shirt"]},
            "ดำ": {"visual": ["black", "dark", "black clothing"]},
            "สีขาว": {"visual": ["white", "light", "white clothing", "white shirt"]},
            "ขาว": {"visual": ["white", "light", "white clothing"]},
            "สีน้ำเงิน": {"visual": ["blue", "navy", "dark blue", "blue shirt"]},
            "น้ำเงิน": {"visual": ["blue", "navy", "dark blue"]},
            "สีฟ้า": {"visual": ["blue", "cyan", "sky blue", "blue shirt"]},
            "ฟ้า": {"visual": ["blue", "cyan", "sky blue"]},
            "สีเหลือง": {"visual": ["yellow", "gold", "yellow shirt"]},
            "เหลือง": {"visual": ["yellow", "gold"]},
            "สีส้ม": {"visual": ["orange", "orange shirt"]},
            "ส้ม": {"visual": ["orange", "orange shirt"]},
            "สีชมพู": {"visual": ["pink", "rose", "pink shirt"]},
            "ชมพู": {"visual": ["pink", "rose"]},
            "สีม่วง": {"visual": ["purple", "violet", "purple shirt"]},
            "ม่วง": {"visual": ["purple", "violet"]},
            "สีเทา": {"visual": ["gray", "grey", "gray shirt"]},
            "เทา": {"visual": ["gray", "grey"]},

            # Clothing & Wearables
            "เสื้อ": {"visual": ["shirt", "t-shirt", "polo", "clothing", "apparel", "jacket", "top"]},
            "กางเกง": {"visual": ["pants", "trousers", "jeans", "shorts"]},
            "แว่น": {"visual": ["glasses", "eyeglasses", "spectacles", "eyewear"]},
            "แว่นตา": {"visual": ["glasses", "eyeglasses", "spectacles"]},
            "หมวก": {"visual": ["hat", "cap", "helmet", "headwear"]},
            "รองเท้า": {"visual": ["shoes", "sneakers", "boots", "footwear"]},
            "กระเป๋า": {"visual": ["bag", "backpack", "handbag", "suitcase"]},

            # People & Subjects
            "คน": {"visual": ["person", "people", "individual", "human", "someone"]},
            "ผู้ชาย": {"visual": ["man", "guy", "male", "gentleman"]},
            "ชาย": {"visual": ["man", "guy", "male"]},
            "หนุ่ม": {"visual": ["young man", "guy", "man"]},
            "ผู้หญิง": {"visual": ["woman", "female", "lady", "girl"]},
            "หญิง": {"visual": ["woman", "female", "lady"]},
            "สาว": {"visual": ["young woman", "girl", "woman"]},
            "เด็ก": {"visual": ["child", "kid", "toddler", "boy", "girl"]},
            "อาจารย์": {"visual": ["teacher", "professor", "lecturer", "presenter", "speaker"]},
            "ครู": {"visual": ["teacher", "instructor", "lecturer"]},
            "ผู้บรรยาย": {"visual": ["presenter", "speaker", "person standing in front"]},
            "นักเรียน": {"visual": ["student", "pupil", "uniform"]},
            "นักศึกษา": {"visual": ["student", "college student", "university student"]},

            # Common standalone object queries. These must reach the English
            # visual encoder instead of being left as Thai-only text.
            "แมว": {"visual": ["cat", "kitten", "domestic cat"]},
            "สุนัข": {"visual": ["dog", "puppy", "domestic dog"]},
            "หมา": {"visual": ["dog", "puppy", "domestic dog"]},
            "cat": {"visual": ["cat", "kitten", "domestic cat"]},
            "dog": {"visual": ["dog", "puppy", "domestic dog"]},

            # Wildlife & Animals (Trail camera and outdoor nature)
            "เสือ": {"visual": ["bobcat", "wildcat", "tiger", "leopard", "feline", "big cat", "lynx", "cougar", "animal"]},
            "เสือดาว": {"visual": ["leopard", "cheetah", "spotted cat", "wildcat"]},
            "แมวป่า": {"visual": ["wildcat", "bobcat", "lynx", "feline", "animal"]},
            "กวาง": {"visual": ["deer", "stag", "antlers", "buck", "fawn", "doe", "animal"]},
            "หมูป่า": {"visual": ["wild boar", "boar", "feral hog", "pig", "animal"]},
            "หมู": {"visual": ["pig", "boar", "swine"]},
            "หมาป่า": {"visual": ["wolf", "coyote", "wild canine", "animal"]},
            "โคโยตี้": {"visual": ["coyote", "wolf", "wild dog", "animal"]},
            "สัตว์": {"visual": ["animal", "wildlife", "creature", "beast"]},
            "สัตว์ป่า": {"visual": ["wildlife", "wild animal", "forest creature", "animal"]},
            "นก": {"visual": ["bird", "wild bird", "woodpecker"]},
            "แรคคูน": {"visual": ["raccoon", "animal"]},
            "กระรอก": {"visual": ["squirrel", "rodent", "animal"]},
            "หมี": {"visual": ["bear", "black bear", "brown bear", "animal"]},

            # Physical Actions & Dynamic Body Movements
            "ใส่": {"visual": ["wearing", "dressed in", "putting on clothing"]},
            "สวม": {"visual": ["wearing", "dressed in", "putting on"]},
            "ถอด": {"visual": ["taking off", "removing clothing", "unbuttoning"]},
            "นั่ง": {"visual": ["sitting", "seated", "sits", "chair", "sofa", "desk"]},
            "ยืน": {"visual": ["standing", "stands upright", "standing up"]},
            "ก้ม": {"visual": ["bending down", "leaning forward", "stooping", "looking down"]},
            "เงย": {"visual": ["looking up", "raising head", "facing upward"]},
            "ยิ้ม": {"visual": ["smiling", "smiles", "happy facial expression", "grin"]},
            "หัวเราะ": {"visual": ["laughing", "laughs", "chuckle", "joyful"]},
            "ยกมือ": {"visual": ["raising hand", "hand raised up", "gesturing with arm", "reaching up"]},
            "โบกมือ": {"visual": ["waving hand", "waving goodbye", "greeting gesture"]},
            "ชี้": {"visual": ["pointing with finger", "indicating", "hand pointing"]},
            "หัน": {"visual": ["turning head", "glancing", "looking towards", "rotating"]},
            "เดิน": {"visual": ["walking", "walk", "stepping", "pedestrian movement", "moving forward"]},
            "กำลังเดิน": {"visual": ["walking", "pedestrian walking", "person walking"]},
            "เดินผ่าน": {"visual": ["walking past", "pedestrian walking past", "person walking"]},
            "เดินวน": {"visual": ["loitering", "pacing back and forth", "suspicious person lingering"]},
            "ก้าว": {"visual": ["stepping", "taking steps", "walking"]},
            "วิ่ง": {"visual": ["running", "jogging", "sprint", "fast movement"]},
            # Vehicle motion is distinct from a person running. Keep these
            # phrases explicit so visual retrieval and the Qwen verifier do
            # not interpret รถยนต์วิ่งผ่าน as human running.
            "วิ่งผ่าน": {"visual": ["car driving past", "vehicle passing", "car moving along road"]},
            "รถยนต์วิ่งผ่าน": {"visual": ["car driving past", "vehicle driving on road", "automobile passing"]},
            "รถยนต์แล่นผ่าน": {"visual": ["car driving past", "automobile driving by", "vehicle moving"]},
            "รถยนต์ขับผ่าน": {"visual": ["car driving past", "car moving along road"]},
            "รถยนต์วิ่ง": {"visual": ["car driving", "vehicle moving on road", "automobile driving"]},
            "รถวิ่ง": {"visual": ["car moving", "vehicle driving on road", "automobile moving"]},
            "ขับผ่าน": {"visual": ["driving past", "car driving on road"]},
            "แล่นผ่าน": {"visual": ["driving past", "automobile moving along road"]},
            "แล่น": {"visual": ["driving", "car cruising on road"]},
            "สอน": {"visual": ["teaching", "lecturing in front of classroom", "instructor speaking"]},
            "ยืนสอน": {"visual": ["standing and lecturing", "teacher standing in front of classroom"]},
            "นั่งเรียน": {"visual": ["students sitting at classroom desks", "pupils attending class"]},
            "เรียน": {"visual": ["studying in classroom", "attending lecture"]},
            "น่าสงสัย": {"visual": ["suspicious person loitering", "unusual lingering behavior", "peering"]},
            "ผิดปกติ": {"visual": ["unusual suspicious activity", "anomaly", "erratic behavior"]},
            "แอบดู": {"visual": ["peering closely", "looking into doorway or window", "looking into car", "suspicious person inspecting"]},
            "แอบส่อง": {"visual": ["peering closely", "peering into classroom doorway or window", "looking into car", "suspicious person inspecting"]},
            "บุกรุก": {"visual": ["intrusion", "trespassing", "unauthorized entry"]},
            "ทะเลาะ": {"visual": ["fighting", "confrontation", "argument"]},
            "ชกต่อย": {"visual": ["fighting", "physical altercation", "assault"]},
            "อุบัติเหตุ": {"visual": ["traffic accident", "collision", "crash"]},
            "รถชน": {"visual": ["car crash", "traffic collision", "accident"]},
            "กระโดด": {"visual": ["jumping", "leaping", "hop", "in mid-air"]},
            "ล้ม": {"visual": ["falling down", "tripping", "collapsing to ground"]},
            "หกล้ม": {"visual": ["falling down", "tripping over", "sprawling on floor"]},
            # University Hallway Anomaly & Suspicious Action Phrases
            "ก้มเก็บของ": {"visual": ["person bending down to pick up item from floor", "crouching down in hallway", "stooping to floor"]},
            "นั่งยอง": {"visual": ["person crouching down", "squatting on hallway floor", "kneeling near floor"]},
            "รื้อกระเป๋า": {"visual": ["person rummaging through bag", "searching inside backpack", "tampering with bag"]},
            "วางกระเป๋าทิ้งไว้": {"visual": ["unattended backpack left on hallway floor", "person placing bag and walking away", "abandoned bag"]},
            "ลืมกระเป๋า": {"visual": ["unattended bag left behind", "abandoned backpack in corridor", "bag alone on floor"]},
            "จับลูกบิด": {"visual": ["person trying door handle", "testing locked doorway", "touching doorknob in hallway"]},
            "งัดตู้": {"visual": ["person tampering with locker", "prying open cabinet", "forcing locker door"]},
            "ล็อกเกอร์": {"visual": ["hallway locker", "student lockers", "person inspecting locker"]},
            "ชะโงกมอง": {"visual": ["person leaning forward peering around corner", "peeking through doorway or window"]},
            "หลบหลังเสา": {"visual": ["person hiding behind pillar", "concealing body behind column", "evasive person peeking"]},
            "หลบมุม": {"visual": ["person ducking behind corner", "hiding around hallway corner", "evasive movement"]},
            "หอบอุปกรณ์": {"visual": ["person carrying bulky equipment", "hauling electronics or monitor down hallway"]},
            "เป็นลม": {"visual": ["person collapsing on hallway floor", "person fainting and lying motionless on ground"]},
            "นอนบนพื้น": {"visual": ["person lying motionless on floor", "collapsed person on hallway ground"]},
            "ผลักกัน": {"visual": ["two people shoving each other", "physical confrontation pushing in hallway"]},
            "ขว้างของ": {"visual": ["person throwing object in hallway", "vandalism hurling item"]},
            "เตะประตู": {"visual": ["person kicking hallway door", "vandalism kicking locker or door"]},

            # Object Manipulation & Tool Interactions
            "หยิบ": {"visual": ["picking up", "grabbing", "taking", "reaching for object", "hand holding"]},
            "จับ": {"visual": ["holding", "grasping", "gripping", "clutching"]},
            "วาง": {"visual": ["placing down", "putting down", "setting on table"]},
            "เปิด": {"visual": ["opening", "unlocking", "turning on"]},
            "ปิด": {"visual": ["closing", "shutting", "turning off"]},
            "ดื่ม": {"visual": ["drinking", "cup", "bottle", "sip", "water glass", "bringing to mouth"]},
            "กิน": {"visual": ["eating", "food plate", "spoon", "fork", "chewing", "meal"]},
            "ทาน": {"visual": ["eating food", "dining", "meal", "holding utensils"]},
            "เท": {"visual": ["pouring liquid", "pouring into cup", "spilling"]},
            "คนส่วนผสม": {"visual": ["stirring", "mixing with spoon", "swirling"]},
            "หั่น": {"visual": ["cutting with knife", "slicing", "chopping food"]},
            "เขียน": {"visual": ["writing", "holding pen", "notebook", "paper", "whiteboard"]},
            "จด": {"visual": ["taking notes", "writing on notepad", "pen and paper"]},
            "พิมพ์": {"visual": ["typing on keyboard", "fingers on laptop", "computer desk"]},
            "ถือ": {"visual": ["carrying", "holding in hands", "bearing"]},
            "ส่ง": {"visual": ["passing object", "handing over", "giving to someone"]},
            "รับ": {"visual": ["receiving object", "accepting item", "reaching out hands"]},
            "ซ่อม": {"visual": ["repairing", "fixing with tools", "wrench", "screwdriver", "inspecting engine"]},
            "เช็ด": {"visual": ["wiping with cloth", "cleaning surface", "polishing"]},
            "กวาด": {"visual": ["sweeping with broom", "cleaning floor"]},

            # Transport, Vehicles & CCTV Locations
            "รถ": {"visual": ["car", "automobile", "vehicle", "street", "road traffic"]},
            "รถยนต์": {"visual": ["car", "automobile", "sedan", "vehicle"]},
            "รถกระบะ": {"visual": ["pickup truck", "white pickup truck", "utility truck"]},
            "รถบรรทุก": {"visual": ["truck", "lorry", "freight truck", "heavy vehicle"]},
            "รถตู้": {"visual": ["van", "minivan", "delivery van"]},
            "รถบัส": {"visual": ["bus", "transit bus", "coach"]},
            "รถเมล์": {"visual": ["bus", "public bus"]},
            "ปั่นจักรยาน": {"visual": ["cyclist riding bicycle", "bicycle rider on street", "bicyclist"]},
            "ขี่จักรยาน": {"visual": ["cyclist riding bicycle", "person riding bike on street"]},
            "ปั่น": {"visual": ["riding bicycle", "cycling", "pedaling"]},
            "ขี่": {"visual": ["riding", "cycling", "riding motorcycle"]},
            "ขับ": {"visual": ["driving", "moving along road"]},
            "ถนน": {"visual": ["road", "street", "highway", "roadway"]},
            "บนถนน": {"visual": ["on street", "on roadway", "road"]},
            "ริมถนน": {"visual": ["sidewalk along street", "roadside", "curb"]},
            "ทางเท้า": {"visual": ["sidewalk", "pedestrian walkway", "pavement"]},
            "ห้องเรียน": {"visual": ["classroom", "school lecture room", "students at desks"]},
            "หน้าห้อง": {"visual": ["standing in front of classroom", "near blackboard"]},
            "หน้าชั้น": {"visual": ["front of classroom", "chalkboard podium"]},
            "ลานจอดรถ": {"visual": ["parking lot", "car park", "parked vehicles"]},
            "โกดัง": {"visual": ["warehouse", "storage pallets", "industrial bay"]},
            "คลังสินค้า": {"visual": ["warehouse", "storage pallets", "forklift"]},
            "ร่ม": {"visual": ["umbrella", "holding umbrella", "person carrying umbrella"]},
            "มอเตอร์ไซค์": {"visual": ["motorcycle", "motorbike", "scooter", "two-wheeler"]},
            "จักรยานยนต์": {"visual": ["motorcycle", "motorbike", "scooter"]},
            "จักรยาน": {"visual": ["bicycle", "bike", "cycling", "cyclist"]},
            "ขับรถ": {"visual": ["driving car", "steering wheel", "driver behind wheel"]},
            "เลี้ยว": {"visual": ["turning", "vehicle turning corner", "curving road"]},
            "เลี้ยวซ้าย": {"visual": ["turning left", "vehicle turning left at corner"]},
            "เลี้ยวขวา": {"visual": ["turning right", "vehicle turning right at intersection"]},
            "ตัดหน้า": {"visual": ["cutting in front", "sudden turn in front of vehicle", "near miss"]},
            "เบรก": {"visual": ["braking", "sudden stop", "vehicle stopping"]},
            "จอด": {"visual": ["parking", "parked car", "stopping at roadside"]},

            # Presentation, Screens & Devices
            "คอมพิวเตอร์": {"visual": ["computer", "laptop", "monitor", "pc desktop", "screen"]},
            "คอม": {"visual": ["computer", "laptop", "monitor", "display"]},
            "โน้ตบุ๊ก": {"visual": ["laptop", "notebook computer", "open laptop"]},
            "โทรศัพท์": {"visual": ["smartphone", "mobile phone", "holding phone", "screen"]},
            "มือถือ": {"visual": ["smartphone", "mobile phone", "cellphone"]},
            "สไลด์": {"visual": ["presentation display", "large screen", "projector screen", "monitor"]},
            "กราฟ": {"visual": ["chart", "bar chart", "diagram", "data plot", "visual graph"]},
            "รูปภาพ": {"visual": ["picture", "photograph", "image display"]}
        }

    def expand_query(self, query: str) -> Dict[str, Any]:
        """
        Decomposes query into fine-grained visual terms and constructs
        bilingual visual search cues for SigLIP 2 and LanceDB FTS.
        """
        q_clean = query.strip()
        q_low = q_clean.lower()
        
        # 1. Regex tokenization
        raw_tokens = re.findall(r'\w+', q_low)
        
        # Keep expansion deterministic.  Set iteration made otherwise
        # identical queries produce different vectors and rankings between
        # processes.
        visual_cues: List[str] = []
        seen_cues: Set[str] = set()

        def add_cue(value: str) -> None:
            value = value.strip()
            if value and value not in seen_cues:
                seen_cues.add(value)
                visual_cues.append(value)

        for token in raw_tokens:
            add_cue(token)
        english_translations: List[str] = []
        action_cues: List[str] = []

        # 2. Longest-Match Substring Matching with span masking so longer
        # compound phrases (e.g. 'วิ่งผ่าน', 'ปั่นจักรยาน') do not get polluted
        # by shorter inner substrings ('วิ่ง', 'รถ'). Preserve query order.
        sorted_keys = sorted(self.concept_dict.keys(), key=lambda x: len(x), reverse=True)
        matched_keys = []
        matched_spans: List[Tuple[int, int, List[str]]] = []
        masked_q = q_low

        for key in sorted_keys:
            start = masked_q.find(key)
            if start != -1:
                matched_keys.append(key)
                mapped = self.concept_dict[key]
                v_terms = mapped.get("visual", [])
                matched_spans.append((start, start + len(key), v_terms))
                for term in v_terms:
                    add_cue(term)
                # Mask only matched Thai substrings so inner tokens don't double-fire.
                if re.search(r"[\u0e00-\u0e7f]", key):
                    masked_q = masked_q[:start] + (" " * len(key)) + masked_q[start + len(key):]

        matched_spans.sort(key=lambda item: item[0])
        english_translations: List[str] = []
        for _, _, v_terms in matched_spans:
            if v_terms:
                english_translations.append(v_terms[0])
                if any(act in v_terms[0] for act in ["ing", "turn", "walk", "run", "drink", "eat", "sit", "stand", "hold", "rid", "driv", "lectur"]):
                    action_cues.append(v_terms[0])

        # 3. Construct Clean English & Bilingual Visual Representations
        unique_en = []
        for en in english_translations:
            if en not in unique_en:
                unique_en.append(en)

        english_visual_str = " ".join(unique_en[:8]).strip()
        if unique_en:
            bilingual_suffix = " ".join(unique_en[:5])
            expanded_str = f"{q_clean} {bilingual_suffix}"
        else:
            expanded_str = q_clean

        return {
            "original_query": q_clean,
            "matched_concepts": matched_keys,
            "visual_keywords": visual_cues,
            "action_keywords": action_cues,
            "english_visual_str": english_visual_str,
            "expanded_search_str": expanded_str
        }

    def get_query_variants(self, query: str) -> List[Tuple[str, float]]:
        """Return deterministic visual query variants for SigLIP 2.

        Thai queries are routed primarily through their clean English visual
        translation while retaining bilingual and original Thai cues so cross-lingual
        retrieval matches English-trained SigLIP 2 performance without breaking
        the 0.60 primary weight contract.
        """
        expanded = self.expand_query(query)
        original = expanded["original_query"]
        bilingual = expanded["expanded_search_str"]
        english_visual = expanded.get("english_visual_str", "")
        actions = expanded.get("action_keywords", [])
        action_variant = "visual action: " + " ".join(actions[:6]) if actions else ""

        has_thai = bool(re.search(r"[\u0e00-\u0e7f]", original))
        if has_thai and english_visual:
            candidates = [(english_visual, 0.60), (bilingual, 0.25), (original, 0.15)]
        else:
            candidates = [(original, 0.60), (bilingual, 0.25), (action_variant, 0.15)]

        seen: Set[str] = set()
        available: List[Tuple[str, float]] = []
        for text, weight in candidates:
            text = text.strip()
            if text and text not in seen:
                seen.add(text)
                available.append((text, weight))
        total = sum(weight for _, weight in available) or 1.0
        return [(text, weight / total) for text, weight in available]

    def get_tta_queries(self, query: str) -> List[Tuple[str, float]]:
        """
        Backward-compatible alias for deterministic visual query variants.
        """
        return self.get_query_variants(query)

    def disentangle_query(self, query: str) -> Dict[str, str]:
        """
        Decomposes natural language query into 3 explicit semantic facets:
        1. Subject Entity (e.g. "person, bicyclist, teacher")
        2. Physical Motion Verb (e.g. "riding bicycle, turning, writing on board")
        3. Spatial Scene Context (e.g. "sidewalk, classroom, street")
        
        Returns:
            Dict with keys: 'subject', 'verb', and 'context'
        """
        q_clean = query.strip()
        q_low = q_clean.lower()

        # Bilingual Entity Mappings
        subject_map = {
            "คน": ["person", "people", "human", "pedestrian"],
            "ผู้ชาย": ["man", "male"],
            "ผู้หญิง": ["woman", "female"],
            "เด็ก": ["child", "kid"],
            "อาจารย์": ["teacher", "instructor", "lecturer"],
            "ครู": ["teacher", "instructor"],
            "ผู้บรรยาย": ["presenter", "speaker"],
            "นักเรียน": ["students", "pupils"],
            "นักศึกษา": ["college students", "students"],
            "รถ": ["car", "automobile", "vehicle"],
            "รถยนต์": ["car", "automobile", "vehicle"],
            "จักรยาน": ["bicycle", "bike", "cyclist"],
            "มอเตอร์ไซค์": ["motorcycle", "motorbike"],
            "person": ["person", "human", "pedestrian"],
            "people": ["people", "pedestrians"],
            "pedestrian": ["pedestrian", "person walking"],
            "cyclist": ["cyclist", "bicyclist", "bike rider"],
            "teacher": ["teacher", "instructor", "lecturer"],
            "lecturer": ["lecturer", "presenter"],
            "instructor": ["instructor", "teacher"],
            "students": ["students", "pupils"],
            "pupils": ["pupils", "students"],
            "car": ["car", "automobile", "vehicle"],
            "automobile": ["automobile", "car"],
            "vehicle": ["vehicle", "car"],
            "bicycle": ["bicycle", "bike"],
            "bike": ["bike", "bicycle"]
        }

        # Bilingual Action & Motion Verb Mappings
        verb_map = {
            "รถยนต์วิ่ง": ["car driving", "vehicle moving on road", "automobile driving"],
            "รถวิ่ง": ["car moving", "vehicle driving on road", "automobile moving"],
            "วิ่งผ่าน": ["vehicle driving past", "car moving past", "driving on road"],
            "ขับผ่าน": ["driving past", "car driving on road"],
            "แล่นผ่าน": ["moving past", "car driving by"],
            "แล่น": ["cruising", "car moving on road"],
            "กำลังเดิน": ["walking", "pedestrian walking"],
            "เดินผ่าน": ["walking past", "pedestrian walking"],
            "ขี่จักรยาน": ["cyclist riding bike", "person riding bicycle"],
            "ปั่นจักรยาน": ["cyclist riding bicycle", "bicyclist pedaling"],
            "ปั่น": ["riding bicycle", "cycling", "pedaling"],
            "ขี่": ["riding", "cycling"],
            "ขับ": ["driving", "moving on roadway"],
            "เลี้ยว": ["turning", "turning corner"],
            "เดิน": ["walking", "stepping forward"],
            "วิ่ง": ["running", "jogging", "moving fast"],
            "กระโดด": ["jumping", "in mid air"],
            "ล้ม": ["falling down"],
            "หกล้ม": ["falling down", "tripping"],
            "ยกมือ": ["raising hand", "hand raised"],
            "โบกมือ": ["waving hand"],
            "ชี้": ["pointing with finger"],
            "เขียน": ["writing", "writing on board"],
            "จด": ["taking notes"],
            "ดื่ม": ["drinking", "holding cup"],
            "กิน": ["eating food"],
            "หยิบ": ["picking up", "reaching for"],
            "จับ": ["holding", "grasping"],
            "วาง": ["placing down"],
            "นั่ง": ["sitting", "seated at desks"],
            "ยืน": ["standing", "standing upright in front"],
            "เปิด": ["opening"],
            "ปิด": ["closing"],
            "ตัดหน้า": ["cutting in front"],
            "เบรก": ["braking", "sudden stop"],
            "walking": ["walking", "stepping forward", "pedestrian moving"],
            "walk": ["walking", "moving on foot"],
            "running": ["running", "jogging", "moving fast"],
            "run": ["running"],
            "riding": ["riding bicycle", "cycling", "pedaling"],
            "ride": ["riding", "cycling"],
            "cycling": ["cycling", "riding bicycle"],
            "driving": ["driving", "moving vehicle", "cruising on road"],
            "drive": ["driving", "moving on road"],
            "moving": ["moving along roadway", "in motion"],
            "standing": ["standing upright", "standing in front of room"],
            "stand": ["standing", "lecturing"],
            "sitting": ["sitting down", "seated at classroom desks"],
            "seated": ["seated at desks", "sitting attending class"],
            "sit": ["sitting", "seated"]
        }

        # Bilingual Spatial Scene & Context Mappings
        context_map = {
            "distance": ["in distance", "far away", "distant view"],
            "ทางไกล": ["in distance", "far background"],
            "ทางเท้า": ["sidewalk", "pedestrian walkway", "pavement"],
            "ริมถนน": ["roadside", "sidewalk along road", "street curb"],
            "ถนน": ["street roadway", "road asphalt", "traffic street"],
            "ห้องเรียน": ["classroom", "school lecture room", "indoor classroom"],
            "หน้าห้อง": ["in front of classroom", "near blackboard", "lecturing area"],
            "หน้าชั้น": ["front of classroom", "chalkboard podium", "teacher area"],
            "สี่แยก": ["intersection", "crossroads"],
            "โต๊ะ": ["classroom desks", "school tables"],
            "เก้าอี้": ["chairs", "classroom seats"],
            "กระดาน": ["blackboard", "whiteboard", "chalkboard"],
            "คอมพิวเตอร์": ["computer screen", "desktop monitor"],
            "street": ["street roadway", "road asphalt", "outdoors"],
            "road": ["road street", "traffic lane", "roadway"],
            "sidewalk": ["sidewalk", "pedestrian walkway", "pavement"],
            "pavement": ["pavement", "sidewalk pathway"],
            "classroom": ["classroom", "school lecture hall", "indoor desks"],
            "front": ["front of classroom", "blackboard podium"],
            "desks": ["classroom desks", "school study desks", "tables"],
            "school": ["school classroom", "lecture hall"]
        }

        subject_tokens = []
        for sk in sorted(subject_map.keys(), key=lambda x: len(x), reverse=True):
            if sk in q_low:
                subject_tokens.extend(subject_map[sk])
                break

        verb_tokens = []
        for vk in sorted(verb_map.keys(), key=lambda x: len(x), reverse=True):
            if vk in q_low:
                verb_tokens.extend(verb_map[vk])
                break

        context_tokens = []
        for ck in sorted(context_map.keys(), key=lambda x: len(x), reverse=True):
            if ck in q_low:
                context_tokens.extend(context_map[ck])
                break

        expanded = self.expand_query(query)
        action_keywords = expanded.get("action_keywords", [])
        visual_keywords = expanded.get("visual_keywords", [])

        sub_str = " ".join(subject_tokens[:3]) if subject_tokens else (visual_keywords[0] if visual_keywords else "subject")
        verb_str = " ".join(verb_tokens[:3]) if verb_tokens else (action_keywords[0] if action_keywords else "action activity")
        ctx_str = " ".join(context_tokens[:3]) if context_tokens else "scene environment"

        return {
            "subject": f"{q_clean} {sub_str}".strip(),
            "verb": f"person or object {verb_str}".strip(),
            "context": f"{ctx_str} background setting".strip(),
        }

# Global singleton
query_expander = VisualQueryDecomposer()
