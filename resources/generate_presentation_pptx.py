# -*- coding: utf-8 -*-
"""
Generator script for Pure-Visual Video Moment Retrieval Presentation (.pptx)
Faithfully matching the attached PDF slide template (CP353761 Seminar Presentation).
Emphasizing:
  1. What is the background / origin of this project? (ที่มาคืออะไร)
  2. Why are we doing this? (ทำไมเราถึงทำอันนี้)
  3. De-emphasizing low-level tech stack and focusing on real-world problems, human pain points,
     the rationale for Pure-Visual and Local On-Premise, conceptual workflow, and user value.
"""

import os
import sys
import shutil
import pptx
from pptx.util import Inches, Pt
from pptx.enum.shapes import MSO_SHAPE
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

# Theme Color Palette matching the attached slide template (100% faithful)
BG_CANVAS = RGBColor(248, 250, 252)       # #F8FAFC Slate 50
CARD_BG = RGBColor(255, 255, 255)         # #FFFFFF Pure White
CARD_BORDER = RGBColor(226, 232, 240)     # #E2E8F0 Subtle Slate 200
TEXT_MAIN = RGBColor(15, 23, 42)          # #0F172A Deep Slate 900
TEXT_TITLE = RGBColor(30, 41, 59)         # #1E293B Slate 800
TEXT_BODY = RGBColor(51, 65, 85)          # #334155 Slate 700
TEXT_MUTED = RGBColor(100, 116, 139)      # #64748B Slate 500

AMBER_ACCENT = RGBColor(217, 119, 6)      # #D97706 Warm Amber 600
AMBER_BG = RGBColor(254, 243, 199)        # #FEF3C7 Amber 100
AMBER_BORDER = RGBColor(251, 191, 36)     # #FBBF24 Amber 400

BLUE_ACCENT = RGBColor(37, 99, 235)       # #2563EB Royal Blue 600
BLUE_BG = RGBColor(239, 246, 255)         # #EFF6FF Blue 50
BLUE_BORDER = RGBColor(191, 219, 254)     # #BFDBFE Blue 200

EMERALD_ACCENT = RGBColor(5, 150, 105)    # #059669 Emerald 600
EMERALD_BG = RGBColor(236, 253, 245)      # #ECFDF5 Emerald 50
EMERALD_BORDER = RGBColor(167, 243, 208)  # #A7F3D0 Emerald 200

RED_ACCENT = RGBColor(220, 38, 38)        # #DC2626 Rose Red 600
RED_BG = RGBColor(254, 242, 242)          # #FEF2F2 Red 50
RED_BORDER = RGBColor(254, 202, 202)      # #FECACA Red 200

NAVY_DARK = RGBColor(15, 23, 42)          # #0F172A Dark Navy Banner
NAVY_SURFACE = RGBColor(30, 58, 138)      # #1E3A8A Deep Navy

FONT_FAMILY = "Segoe UI"
TOTAL_SLIDES = 12

def create_deck(output_path):
    prs = pptx.Presentation()
    # 16:9 Standard Widescreen
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]
    
    def add_blank_slide():
        slide = prs.slides.add_slide(blank_layout)
        # Background Canvas
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
        bg.fill.solid()
        bg.fill.fore_color.rgb = BG_CANVAS
        bg.line.fill.background()
        return slide

    def add_header(slide, breadcrumb, title, subtitle):
        # Amber decorative bar
        bar = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(0.52), Inches(0.4), Inches(0.06))
        bar.fill.solid()
        bar.fill.fore_color.rgb = AMBER_ACCENT
        bar.line.fill.background()
        
        # Breadcrumb label
        tb_bc = slide.shapes.add_textbox(Inches(1.3), Inches(0.42), Inches(10), Inches(0.3))
        tf_bc = tb_bc.text_frame
        tf_bc.word_wrap = True
        tf_bc.margin_left = tf_bc.margin_right = tf_bc.margin_top = tf_bc.margin_bottom = 0
        p_bc = tf_bc.paragraphs[0]
        p_bc.text = breadcrumb
        p_bc.font.name = FONT_FAMILY
        p_bc.font.size = Pt(11.5)
        p_bc.font.bold = True
        p_bc.font.color.rgb = AMBER_ACCENT
        
        # Main Title
        tb_t = slide.shapes.add_textbox(Inches(0.8), Inches(0.78), Inches(11.733), Inches(0.62))
        tf_t = tb_t.text_frame
        tf_t.word_wrap = True
        tf_t.margin_left = tf_t.margin_right = tf_t.margin_top = tf_t.margin_bottom = 0
        p_t = tf_t.paragraphs[0]
        p_t.text = title
        p_t.font.name = FONT_FAMILY
        p_t.font.size = Pt(22)
        p_t.font.bold = True
        p_t.font.color.rgb = TEXT_MAIN
        
        # Subtitle / Tagline
        tb_sub = slide.shapes.add_textbox(Inches(0.8), Inches(1.42), Inches(11.733), Inches(0.45))
        tf_sub = tb_sub.text_frame
        tf_sub.word_wrap = True
        tf_sub.margin_left = tf_sub.margin_right = tf_sub.margin_top = tf_sub.margin_bottom = 0
        p_sub = tf_sub.paragraphs[0]
        p_sub.text = subtitle
        p_sub.font.name = FONT_FAMILY
        p_sub.font.size = Pt(12)
        p_sub.font.color.rgb = TEXT_MUTED

    def add_footer(slide, slide_num):
        # Footer divider line
        div = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(7.0), Inches(11.733), Inches(0.015))
        div.fill.solid()
        div.fill.fore_color.rgb = CARD_BORDER
        div.line.fill.background()
        
        # Footer text left
        tb_f = slide.shapes.add_textbox(Inches(0.8), Inches(7.08), Inches(8.0), Inches(0.3))
        tf_f = tb_f.text_frame
        tf_f.margin_left = tf_f.margin_right = tf_f.margin_top = tf_f.margin_bottom = 0
        p_f = tf_f.paragraphs[0]
        p_f.text = "การเสนอเค้าโครงโครงงานคอมพิวเตอร์ | CP353761 สัมมนาทางวิทยาการคอมพิวเตอร์"
        p_f.font.name = FONT_FAMILY
        p_f.font.size = Pt(9.5)
        p_f.font.color.rgb = TEXT_MUTED
        
        # Slide number right
        tb_num = slide.shapes.add_textbox(Inches(11.3), Inches(7.08), Inches(1.233), Inches(0.3))
        tf_num = tb_num.text_frame
        tf_num.margin_left = tf_num.margin_right = tf_num.margin_top = tf_num.margin_bottom = 0
        p_num = tf_num.paragraphs[0]
        p_num.alignment = PP_ALIGN.RIGHT
        p_num.text = f"{slide_num:02d} / {TOTAL_SLIDES:02d}"
        p_num.font.name = FONT_FAMILY
        p_num.font.size = Pt(10)
        p_num.font.bold = True
        p_num.font.color.rgb = TEXT_MUTED

    def create_card(slide, left, top, width, height, bg_color=CARD_BG, border_color=CARD_BORDER):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        card.fill.solid()
        card.fill.fore_color.rgb = bg_color
        card.line.color.rgb = border_color
        card.line.width = Pt(1.2)
        return card

    # ==========================================
    # SLIDE 1: COVER SLIDE (Matching Page 1 Template)
    # ==========================================
    s1 = add_blank_slide()
    
    # Top badge pill
    top_badge = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(0.65), Inches(5.8), Inches(0.42))
    top_badge.fill.solid()
    top_badge.fill.fore_color.rgb = BLUE_BG
    top_badge.line.color.rgb = BLUE_BORDER
    top_badge.line.width = Pt(1)
    tf_tb = top_badge.text_frame
    tf_tb.margin_left = Inches(0.2)
    p_tb = tf_tb.paragraphs[0]
    p_tb.text = "การเสนอเค้าโครงโครงงานคอมพิวเตอร์ | CP353761 สัมมนาทางวิทยาการคอมพิวเตอร์"
    p_tb.font.name = FONT_FAMILY
    p_tb.font.size = Pt(11)
    p_tb.font.bold = True
    p_tb.font.color.rgb = BLUE_ACCENT
    
    # Main Thai Title
    tb_title1 = s1.shapes.add_textbox(Inches(0.8), Inches(1.35), Inches(8.6), Inches(1.5))
    tf_title1 = tb_title1.text_frame
    tf_title1.word_wrap = True
    tf_title1.margin_left = tf_title1.margin_right = tf_title1.margin_top = tf_title1.margin_bottom = 0
    p_t1 = tf_title1.paragraphs[0]
    p_t1.text = "ระบบสืบค้นและระบุช่วงเวลาในวิดีโอ"
    p_t1.font.name = FONT_FAMILY
    p_t1.font.size = Pt(36)
    p_t1.font.bold = True
    p_t1.font.color.rgb = NAVY_SURFACE
    p_t1.space_after = Pt(4)
    
    p_t2 = tf_title1.add_paragraph()
    p_t2.text = "ด้วยภาษาธรรมชาติแบบไฮบริดหลายมิติ"
    p_t2.font.name = FONT_FAMILY
    p_t2.font.size = Pt(36)
    p_t2.font.bold = True
    p_t2.font.color.rgb = NAVY_SURFACE
    
    # English Subtitle with Amber accent bar
    bar_s1 = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(3.18), Inches(0.45), Inches(0.07))
    bar_s1.fill.solid()
    bar_s1.fill.fore_color.rgb = AMBER_ACCENT
    bar_s1.line.fill.background()
    
    tb_eng = s1.shapes.add_textbox(Inches(1.38), Inches(3.08), Inches(8.0), Inches(0.45))
    tf_eng = tb_eng.text_frame
    tf_eng.margin_left = tf_eng.margin_right = tf_eng.margin_top = tf_eng.margin_bottom = 0
    p_eng = tf_eng.paragraphs[0]
    p_eng.text = "Pure-Visual Video Moment Retrieval and Temporal Localization System"
    p_eng.font.name = FONT_FAMILY
    p_eng.font.size = Pt(15.5)
    p_eng.font.bold = True
    p_eng.font.color.rgb = AMBER_ACCENT
    
    # Focus callout pill (Emphasizing background & motivation)
    tb_callout = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(3.62), Inches(8.2), Inches(0.38))
    tb_callout.fill.solid()
    tb_callout.fill.fore_color.rgb = AMBER_BG
    tb_callout.line.color.rgb = AMBER_BORDER
    tb_callout.line.width = Pt(1)
    tf_c = tb_callout.text_frame
    tf_c.margin_left = Inches(0.2)
    p_c = tf_c.paragraphs[0]
    p_c.text = "🎯 นำเสนอ: เจาะลึกที่มา ความสำคัญ ปัญหาคอขวด และแรงจูงใจในการแก้ปัญหา"
    p_c.font.name = FONT_FAMILY
    p_c.font.size = Pt(11)
    p_c.font.bold = True
    p_c.font.color.rgb = RGBColor(180, 83, 9)

    # Decorative Right Feature Card (Faithful to Page 1 visual of attached PDF)
    feat_card = create_card(s1, Inches(9.6), Inches(1.35), Inches(2.933), Inches(2.65))
    # Add 6 mini feature badges inside (2 rows x 3 cols)
    mini_badges = [
        ("🎬", "Video", BLUE_BG, BLUE_ACCENT),
        ("🔍", "Search", AMBER_BG, AMBER_ACCENT),
        ("⏱️", "Time", EMERALD_BG, EMERALD_ACCENT),
        ("🌐", "Natural", AMBER_BG, AMBER_ACCENT),
        ("🖼️", "Visual", BLUE_BG, BLUE_ACCENT),
        ("⚡", "Instant", EMERALD_BG, EMERALD_ACCENT),
    ]
    for b_idx, (b_icon, b_lbl, b_bg, b_fg) in enumerate(mini_badges):
        row = b_idx // 3
        col = b_idx % 3
        bx = Inches(9.8 + col * 0.9)
        by = Inches(1.55 + row * 1.15)
        b_box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, bx, by, Inches(0.75), Inches(0.75))
        b_box.fill.solid()
        b_box.fill.fore_color.rgb = b_bg
        b_box.line.fill.background()
        tf_bb = b_box.text_frame
        tf_bb.word_wrap = False
        tf_bb.margin_left = tf_bb.margin_right = tf_bb.margin_top = tf_bb.margin_bottom = 0
        p_b1 = tf_bb.paragraphs[0]
        p_b1.alignment = PP_ALIGN.CENTER
        p_b1.text = b_icon
        p_b1.font.size = Pt(18)
        p_b2 = tf_bb.add_paragraph()
        p_b2.alignment = PP_ALIGN.CENTER
        p_b2.text = b_lbl
        p_b2.font.name = FONT_FAMILY
        p_b2.font.size = Pt(8.5)
        p_b2.font.bold = True
        p_b2.font.color.rgb = b_fg

    # Presenters & Advisor Grid (3 cards at bottom)
    card_w = Inches(3.7)
    card_h = Inches(1.85)
    
    # Student 1
    c1 = create_card(s1, Inches(0.8), Inches(4.3), card_w, card_h)
    tf1 = c1.text_frame
    tf1.word_wrap = True
    tf1.margin_left = tf1.margin_right = tf1.margin_top = Inches(0.25)
    p = tf1.paragraphs[0]
    p.text = "👤 ผู้ทำโครงงาน"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(11)
    p.font.color.rgb = TEXT_MUTED
    p.space_after = Pt(4)
    p = tf1.add_paragraph()
    p.text = "นายแทนคุณ พันธ์นิกลุ"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = TEXT_MAIN
    p.space_after = Pt(2)
    p = tf1.add_paragraph()
    p.text = "รหัสนักศึกษา 673380301-0"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(12)
    p.font.color.rgb = TEXT_MUTED
    
    # Student 2
    c2 = create_card(s1, Inches(4.8), Inches(4.3), card_w, card_h)
    tf2 = c2.text_frame
    tf2.word_wrap = True
    tf2.margin_left = tf2.margin_right = tf2.margin_top = Inches(0.25)
    p = tf2.paragraphs[0]
    p.text = "👤 ผู้ทำโครงงาน"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(11)
    p.font.color.rgb = TEXT_MUTED
    p.space_after = Pt(4)
    p = tf2.add_paragraph()
    p.text = "นายศิฆรินทร์ อุปจันทร์"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = TEXT_MAIN
    p.space_after = Pt(2)
    p = tf2.add_paragraph()
    p.text = "รหัสนักศึกษา 673380292-5"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(12)
    p.font.color.rgb = TEXT_MUTED
    
    # Advisor
    c3 = create_card(s1, Inches(8.8), Inches(4.3), card_w, card_h)
    tf3 = c3.text_frame
    tf3.word_wrap = True
    tf3.margin_left = tf3.margin_right = tf3.margin_top = Inches(0.25)
    p = tf3.paragraphs[0]
    p.text = "🎓 อาจารย์ที่ปรึกษา"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(11)
    p.font.color.rgb = TEXT_MUTED
    p.space_after = Pt(4)
    p = tf3.add_paragraph()
    p.text = "รศ. ดร.ชานนท์ เดชสุภา"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = NAVY_SURFACE
    p.space_after = Pt(2)
    p = tf3.add_paragraph()
    p.text = "วิทยาลัยการคอมพิวเตอร์ มหาวิทยาลัยขอนแก่น"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(12)
    p.font.color.rgb = TEXT_MUTED
    
    # Institution Footer
    tb_inst = s1.shapes.add_textbox(Inches(0.8), Inches(6.5), Inches(11.733), Inches(0.4))
    tf_inst = tb_inst.text_frame
    p_inst = tf_inst.paragraphs[0]
    p_inst.text = "สาขาวิชาวิทยาการคอมพิวเตอร์ วิทยาลัยการคอมพิวเตอร์ มหาวิทยาลัยขอนแก่น | ภาคเรียนที่ 1 ปีการศึกษา 2569 | กันยายน 2569"
    p_inst.font.name = FONT_FAMILY
    p_inst.font.size = Pt(10.5)
    p_inst.font.color.rgb = TEXT_MUTED
    
    # ==========================================
    # SLIDE 2: AGENDA (Rule of Three)
    # ==========================================
    s2 = add_blank_slide()
    add_header(s2, "วาระการนำเสนอ", "โครงสร้างการนำเสนอตามหลัก Rule of Three", "สมองจดจำได้ดีที่สุดในกลุ่ม 3 อย่าง — เราจึงแบ่งการนำเสนอเป็น 3 ประเด็นเพื่อเข้าใจที่มาและคุณค่าของโครงงาน")
    add_footer(s2, 2)
    
    agenda_w = Inches(3.7)
    agenda_h = Inches(4.5)
    
    agendas = [
        ("01", "จุดเริ่มต้นและปัญหาคอขวด", "ที่มาของปัญหาในยุคที่วิดีโอยาวเติบโตล้นหลาม และวิกฤต Manual Video Scrubbing", [
            "ปริมาณวิดีโอความยาวสูงเติบโตก้าวกระโดด",
            "ภาระการเลื่อนแถบเวลา (Manual Scrubbing)",
            "ความไร้ประสิทธิภาพของ Metadata แบบเดิม",
            "การค้นหาเหตุการณ์สั้นไม่กี่วินาทีในคลิปหลายชั่วโมง"
        ], "สไลด์ 03 – 04", BLUE_ACCENT, BLUE_BG, BLUE_BORDER),
        ("02", "ทำไมต้อง Pure-Visual & Local", "ทำไมระบบเดิมถึงล้มเหลว และทำไมโครงงานนี้ถึงเป็นคำตอบที่แท้จริง", [
            "ทำไมการพึ่งพาเสียง (Speech/ASR) จึงไม่พอ",
            "ความเสี่ยงด้านข้อมูลและต้นทุนมหาศาลของ Cloud",
            "ปรัชญา Pure-Visual: สืบจากภาพจริง 100%",
            "การประมวลผล Local On-Premise เพื่อความปลอดภัย"
        ], "สไลด์ 05 – 07", AMBER_ACCENT, AMBER_BG, AMBER_BORDER),
        ("03", "คุณค่า นวัตกรรม และประโยชน์จริง", "เปลี่ยนข้อมูลวิดีโอจากภาระ ให้กลายเป็นคลังความรู้ที่เข้าถึงได้ในพริบตา", [
            "แนวคิดการทำงาน 3 สเต็ปแบบเข้าใจง่าย",
            "ประสบการณ์ผู้ใช้: Relevance Heatmap & Auto-Seek",
            "กลุ่มผู้ได้รับประโยชน์ในชีวิตจริง (EdTech, CCTV, etc.)",
            "สรุปคุณค่าและการนำไปใช้จริงอย่างยั่งยืน"
        ], "สไลด์ 08 – 11", EMERALD_ACCENT, EMERALD_BG, EMERALD_BORDER),
    ]
    
    for i, (num, h_text, desc, items, slide_range, acc_color, pill_bg, pill_border) in enumerate(agendas):
        x = Inches(0.8 + i * 4.0)
        c = create_card(s2, x, Inches(2.1), agenda_w, agenda_h)
        tf = c.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = Inches(0.28)
        
        p = tf.paragraphs[0]
        p.text = num
        p.font.name = FONT_FAMILY
        p.font.size = Pt(28)
        p.font.bold = True
        p.font.color.rgb = acc_color
        p.space_after = Pt(2)
        
        p = tf.add_paragraph()
        p.text = h_text
        p.font.name = FONT_FAMILY
        p.font.size = Pt(16)
        p.font.bold = True
        p.font.color.rgb = TEXT_MAIN
        p.space_after = Pt(6)
        
        p = tf.add_paragraph()
        p.text = desc
        p.font.name = FONT_FAMILY
        p.font.size = Pt(11)
        p.font.color.rgb = TEXT_MUTED
        p.space_after = Pt(10)
        
        for item in items:
            p = tf.add_paragraph()
            p.text = f"•  {item}"
            p.font.name = FONT_FAMILY
            p.font.size = Pt(11)
            p.font.color.rgb = TEXT_BODY
            p.space_after = Pt(4)
            
        p = tf.add_paragraph()
        p.text = f"📌 {slide_range}"
        p.font.name = FONT_FAMILY
        p.font.size = Pt(10.5)
        p.font.bold = True
        p.font.color.rgb = acc_color
        p.space_before = Pt(8)

    # ==========================================
    # SLIDE 3: EXPLOSION OF LONG-FORM VIDEOS (ที่มา)
    # ==========================================
    s3 = add_blank_slide()
    add_header(s3, "ส่วนที่ 01 — จุดเริ่มต้นและปัญหาคอขวด", "ที่มาของโครงงาน: โลกในยุคที่ข้อมูลวิดีโอความยาวสูงเติบโตก้าวกระโดด", "วิดีโอได้กลายเป็นคลังความรู้และหลักฐานหลักของสังคมปัจจุบัน แต่กลับสร้างภาระมหาศาลในการเข้าถึงเนื้อหา")
    add_footer(s3, 3)
    
    v_cards = [
        ("🎓", "วิดีโอบันทึกการเรียนการสอน (Lectures)", "การเรียนออนไลน์และการสัมมนาวิชาการมีความยาว 2–4 ชั่วโมงต่อคาบ แต่ละมหาวิทยาลัยมีวิดีโอสะสมนับหมื่นชั่วโมง แต่นักศึกษากลับเข้าไม่ถึงเนื้อหาที่ต้องการทบทวนอย่างตรงจุด", "คลังความรู้มหึมาที่ถูกทอดทิ้ง", BLUE_ACCENT, BLUE_BG),
        ("💼", "การประชุมและงานสัมมนาองค์กร (Meetings)", "การประชุมผ่านระบบออนไลน์ (Zoom/Teams) บันทึกข้อมูลหลายสิบชั่วโมงต่อสัปดาห์ มติการตัดสินใจและข้อถกเถียงสำคัญจมหายไปในฟุตเทจโดยไม่มีใครเปิดดูย้อนหลังทั้งหมด", "ข้อมูลการตัดสินใจจมหาย", AMBER_ACCENT, AMBER_BG),
        ("🚗", "ฟุตเทจกล้องหน้ารถและการจราจร (Dashcam)", "ยานพาหนะและระบบขนส่งบันทึกวิดีโอต่อเนื่องตลอด 24 ชั่วโมง แต่เหตุการณ์วิกฤต เช่น อุบัติเหตุ การเฉี่ยวชน หรือรถเลี้ยวตัดหน้า เกิดขึ้นเพียงสั้นๆ ไม่กี่วินาที", "เหตุการณ์วิกฤตเกิดขึ้นสั้นมาก", EMERALD_ACCENT, EMERALD_BG),
        ("🏢", "กล้องวงจรปิดเพื่อความปลอดภัย (CCTV)", "กล้องรักษาความปลอดภัยหลายหมื่นตัวบันทึกภาพตลอดเวลา เมื่อเกิดเหตุร้าย ผู้รับผิดชอบต้องระดมกำลังเจ้าหน้าที่มานั่งไล่ดูฟุตเทจย้อนหลังเป็นวันๆ", "ใช้กำลังคนและเวลาตรวจมหาศาล", RED_ACCENT, RED_BG),
    ]
    
    cw = Inches(5.7)
    ch = Inches(2.1)
    coords = [
        (Inches(0.8), Inches(2.1)),
        (Inches(6.8), Inches(2.1)),
        (Inches(0.8), Inches(4.5)),
        (Inches(6.8), Inches(4.5)),
    ]
    
    for (icon, title, desc, tag, acc, bg_pill), (cx, cy) in zip(v_cards, coords):
        c = create_card(s3, cx, cy, cw, ch)
        tf = c.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = Inches(0.25)
        
        p = tf.paragraphs[0]
        p.text = f"{icon}  {title}"
        p.font.name = FONT_FAMILY
        p.font.size = Pt(14.5)
        p.font.bold = True
        p.font.color.rgb = TEXT_MAIN
        p.space_after = Pt(4)
        
        p = tf.add_paragraph()
        p.text = desc
        p.font.name = FONT_FAMILY
        p.font.size = Pt(11)
        p.font.color.rgb = TEXT_BODY
        p.space_after = Pt(6)
        
        p = tf.add_paragraph()
        p.text = f"⚡ ผลกระทบ: {tag}"
        p.font.name = FONT_FAMILY
        p.font.size = Pt(10)
        p.font.bold = True
        p.font.color.rgb = acc

    # ==========================================
    # SLIDE 4: THE CORE BOTTLENECK (ทำไมเราถึงทำอันนี้)
    # ==========================================
    s4 = add_blank_slide()
    add_header(s4, "ส่วนที่ 01 — จุดเริ่มต้นและปัญหาคอขวด", "ทำไมการค้นหาเหตุการณ์ในวิดีโอยาวจึงเป็นปัญหาคอขวดที่ทรมานที่สุด?", "เปรียบเสมือน \"การงมเข็มในมหาสมุทร\" — ผู้ใช้งานต้องแลกเวลาหลายชั่วโมงเพื่อหาเหตุการณ์สำคัญเพียงไม่กี่วินาที")
    add_footer(s4, 4)
    
    pain_cards = [
        ("⏳", "วิกฤต Manual Video Scrubbing", [
            "ผู้ใช้ต้องเปิดดูและเลื่อนแถบเวลา (Time Bar) แบบสุ่มไปเรื่อยๆ",
            "เสียเวลาหลายสิบนาทีถึงหลายชั่วโมงเพื่อหาช่วงเวลาสั้น ๆ 10–30 วินาที",
            "เกิดความเหนื่อยล้าทางสายตา (Eye Fatigue) และเสี่ยงต่อการเลื่อนข้ามจุดสำคัญ"
        ], "สูญเสียเวลาและพลังงานมหาศาล", RED_ACCENT),
        ("🏷️", "ความไร้ประโยชน์ของ Metadata เดิม", [
            "ระบบค้นหาแบบเดิมรู้เพียง 'ชื่อไฟล์' หรือ 'แท็กภาพรวม' ของวิดีโอ",
            "ไม่สามารถเจาะลึกเข้าไปในเนื้อหาระดับวินาที (Fine-grained Blindness)",
            "ไม่สามารถตอบได้ว่าสิ่งที่ต้องการเกิดขึ้นที่นาทีไหนหรือจบลงเมื่อไหร่"
        ], "ค้นได้แค่ชื่อคลิป แต่เข้าไม่ถึงเนื้อหา", AMBER_ACCENT),
        ("💬", "คำค้นหาในชีวิตจริงมีความซับซ้อน", [
            "มนุษย์จดจำเหตุการณ์เป็นภาพและการกระทำ (Actions & Interventions)",
            "เช่น 'ตอนที่มีคนสวมเสื้อแดงเดินมาหยิบกระเป๋าบนโต๊ะ'",
            "ระบบแบบเดิมไม่เข้าใจความสัมพันธ์เชิงพื้นที่และกิจกรรมเหล่านี้เลย"
        ], "ไม่เข้าใจภาษาธรรมชาติที่เชื่อมโยงกับภาพ", BLUE_ACCENT),
    ]
    
    for i, (icon, title, points, tag, acc) in enumerate(pain_cards):
        x = Inches(0.8 + i * 4.0)
        c = create_card(s4, x, Inches(2.1), Inches(3.7), Inches(4.5))
        tf = c.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = Inches(0.28)
        
        p = tf.paragraphs[0]
        p.text = f"{icon}  {title}"
        p.font.name = FONT_FAMILY
        p.font.size = Pt(15)
        p.font.bold = True
        p.font.color.rgb = TEXT_MAIN
        p.space_after = Pt(10)
        
        for pt in points:
            p = tf.add_paragraph()
            p.text = f"•  {pt}"
            p.font.name = FONT_FAMILY
            p.font.size = Pt(11)
            p.font.color.rgb = TEXT_BODY
            p.space_after = Pt(6)
            
        p = tf.add_paragraph()
        p.text = f"⚠️ บทสรุป: {tag}"
        p.font.name = FONT_FAMILY
        p.font.size = Pt(10.5)
        p.font.bold = True
        p.font.color.rgb = acc
        p.space_before = Pt(12)

    # ==========================================
    # SLIDE 5: WHY AUDIO / ASR FAILS
    # ==========================================
    s5 = add_blank_slide()
    add_header(s5, "ส่วนที่ 02 — ทำไมต้องเป็น Pure-Visual", "ทำไมระบบค้นหาด้วยเสียงพูด (Speech-to-Text) จึงล้มเหลวในหลายบริบท?", "เสียงพูดสะท้อนเพียงสิ่งที่มีคน \"เอ่ยปาก\" แต่ความจริงส่วนใหญ่ในวิดีโอเกิดขึ้น \"เชิงภาพและกายภาพ\"")
    add_footer(s5, 5)
    
    audio_flaws = [
        ("🔇", "ฟุตเทจจำนวนมาก 'ไม่มีเสียงเลย'", [
            "กล้องวงจรปิด CCTV ส่วนใหญ่ไม่มีการบันทึกเสียงเพื่อความปลอดภัยและประหยัดพื้นที่",
            "กล้องหน้ารถยนต์จำนวนมากถูกตั้งค่าปิดไมโครโฟนเพื่อความเป็นส่วนตัวในห้องโดยสาร",
            "การทดลองในห้องแล็บหรือขั้นตอนอุตสาหกรรมไม่มีบทสนทนา",
            "➡️ ระบบที่พึ่งพาเสียงพูด (ASR) จะกลายเป็นอัมพาตและไม่สามารถค้นหาอะไรได้เลย"
        ], "ไร้ความหมายเมื่อไม่มีเสียง", RED_ACCENT),
        ("🏃‍♂️", "การกระทำเชิงกายภาพ 'ไม่มีการพูดออกมา'", [
            "การกระทำสำคัญในชีวิตจริงไม่มีใครบรรยายเป็นคำพูดขณะทำ เช่น:",
            "  - 'ตอนที่มีคนหยิบแฟ้มเอกสารไปจากโต๊ะทำงาน'",
            "  - 'ตอนที่รถจักรยานยนต์เลี้ยวตัดหน้ากะทันหันก่อนถึงทางแยก'",
            "  - 'ช่วงที่อาจารย์เริ่มเขียนสมการลงบนกระดานไวท์บอร์ด'",
            "➡️ เหตุการณ์เหล่านี้บันทึกอยู่บน 'เฟรมภาพ' เท่านั้น ไม่เคยปรากฏในเสียง"
        ], "การกระทำไม่เคยปรากฏในคำพูด", AMBER_ACCENT),
        ("🔊", "มลภาวะทางเสียงและสำเนียงที่ผิดเพี้ยน", [
            "เสียงสะท้อนและเสียงรบกวนในห้องเรียน/ห้องประชุมขนาดใหญ่",
            "สำเนียงภาษา เสียงแตก หรือเสียงแตรรถบนท้องถนน บดบังสัญญาณเสียงพูด",
            "คำศัพท์เฉพาะทางด้านเทคนิค/ชื่อคน มักถูกถอดความเป็นตัวอักษรผิดพลาด",
            "➡️ ความคลาดเคลื่อนของ Speech Recognition ส่งผลให้ค้นหาไม่พบข้อมูลจริง"
        ], "ความคลาดเคลื่อนทางเสียงสูงมาก", BLUE_ACCENT),
    ]
    
    for i, (icon, title, points, tag, acc) in enumerate(audio_flaws):
        x = Inches(0.8 + i * 4.0)
        c = create_card(s5, x, Inches(2.1), Inches(3.7), Inches(4.5))
        tf = c.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = Inches(0.28)
        
        p = tf.paragraphs[0]
        p.text = f"{icon} {title}"
        p.font.name = FONT_FAMILY
        p.font.size = Pt(14.5)
        p.font.bold = True
        p.font.color.rgb = TEXT_MAIN
        p.space_after = Pt(8)
        
        for pt in points:
            p = tf.add_paragraph()
            p.text = pt
            p.font.name = FONT_FAMILY
            p.font.size = Pt(10.8)
            p.font.color.rgb = TEXT_BODY
            p.space_after = Pt(4)
            
        p = tf.add_paragraph()
        p.text = f"🎯 ประเด็นชี้ขาด: {tag}"
        p.font.name = FONT_FAMILY
        p.font.size = Pt(10.5)
        p.font.bold = True
        p.font.color.rgb = acc
        p.space_before = Pt(8)

    # ==========================================
    # SLIDE 6: WHY NOT CLOUD?
    # ==========================================
    s6 = add_blank_slide()
    add_header(s6, "ส่วนที่ 02 — ทำไมต้องเป็น Local On-Premise", "ทำไมถึงไม่ควรส่งวิดีโอขึ้นคลาวด์? (Why Not Cloud AI?)", "การนำไฟล์วิดีโอขนาดใหญ่ส่งออกไปประมวลผลบน Cloud สร้างความเสี่ยงวิกฤต 3 ด้านที่องค์กรยอมรับไม่ได้")
    add_footer(s6, 6)
    
    cloud_cards = [
        ("🔒", "ความเป็นส่วนตัวและข้อกฎหมาย (Data Privacy & PDPA)", [
            "วิดีโอประชุมภายในองค์กร มักมีข้อมูลความลับทางธุรกิจ แผนงาน และงบประมาณที่ไม่สามารถเปิดเผยได้",
            "ฟุตเทจจากกล้องวงจรปิดในองค์กรและภาพใบหน้านักศึกษา เป็นข้อมูลส่วนบุคคลตาม พ.ร.บ. คุ้มครองข้อมูลส่วนบุคคล (PDPA)",
            "การส่งข้อมูลเหล่านี้ไปยังเซิร์ฟเวอร์คลาวด์ภายนอกประเทศ ก่อให้เกิดความเสี่ยงทางกฎหมายและการรั่วไหลของข้อมูลองค์กร"
        ], "ความเสี่ยงข้อมูลหลุดรั่วและผิดกฎหมาย", RED_ACCENT),
        ("💸", "ต้นทุน API รายชั่วโมงที่สูงจนควบคุมไม่ได้ (Cost Bottleneck)", [
            "โมเดล Cloud VLM ชั้นนำ (เช่น GPT-4V หรือ Gemini Cloud API) คิดค่าบริการตามจำนวนโทเคนและระยะเวลาวิดีโอ",
            "วิดีโอความยาว 1 ชั่วโมงอาจมีค่าใช้จ่ายประมวลผลหลักสิบถึงหลักร้อยบาทต่อการเรียกดู",
            "หากองค์กรหรือมหาวิทยาลัยมีวิดีโอสะสมหลายพันชั่วโมง ต้นทุนสะสมรายเดือนจะพุ่งสูงจนไม่สามารถใช้งานได้อย่างยั่งยืน"
        ], "ค่าบริการรายเดือนบานปลายจนไม่คุ้มค่า", AMBER_ACCENT),
        ("🌐", "ปัญหาคอขวดด้านแบนด์วิดท์และการทำงานออฟไลน์ (Bandwidth Limits)", [
            "ไฟล์วิดีโอความละเอียดสูง (1080p / 4K) มีขนาดไฟล์หลายกิกะไบต์ต่อคลิป",
            "การอัปโหลดไฟล์วิดีโอขนาดใหญ่ขึ้นคลาวด์ใช้เวลานาน และแย่งแบนด์วิดท์เครือข่ายขององค์กรอย่างหนัก",
            "ไม่สามารถใช้งานได้ในพื้นที่ห่างไกล รถสายตรวจ หรือระบบเครือข่ายความปลอดภัยแบบปิด (Air-gapped Environment)"
        ], "อัปโหลดช้า และใช้ในระบบปิดไม่ได้", BLUE_ACCENT),
    ]
    
    for i, (icon, title, points, tag, acc) in enumerate(cloud_cards):
        x = Inches(0.8 + i * 4.0)
        c = create_card(s6, x, Inches(2.1), Inches(3.7), Inches(4.5))
        tf = c.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = Inches(0.28)
        
        p = tf.paragraphs[0]
        p.text = f"{icon}  {title}"
        p.font.name = FONT_FAMILY
        p.font.size = Pt(14)
        p.font.bold = True
        p.font.color.rgb = TEXT_MAIN
        p.space_after = Pt(8)
        
        for pt in points:
            p = tf.add_paragraph()
            p.text = f"•  {pt}"
            p.font.name = FONT_FAMILY
            p.font.size = Pt(10.8)
            p.font.color.rgb = TEXT_BODY
            p.space_after = Pt(4)
            
        p = tf.add_paragraph()
        p.text = f"🚫 จุดตายของ Cloud: {tag}"
        p.font.name = FONT_FAMILY
        p.font.size = Pt(10.5)
        p.font.bold = True
        p.font.color.rgb = acc
        p.space_before = Pt(8)

    # ==========================================
    # SLIDE 7: OUR PHILOSOPHY (Pure-Visual & Local)
    # ==========================================
    s7 = add_blank_slide()
    add_header(s7, "ส่วนที่ 02 — ทางออกเชิงแนวคิด", "ปรัชญาของระบบ: สืบจากภาพจริง 100% และประมวลผลบนเครื่องส่วนบุคคล", "การแก้ปัญหาที่ยั่งยืนต้องเข้าใจสิ่งที่เกิดขึ้นด้วยสายตาจริง และรักษาความลับของข้อมูลไว้ภายในเครื่องของผู้ใช้")
    add_footer(s7, 7)
    
    pw = Inches(5.7)
    ph = Inches(4.5)
    
    # Left Card: Pure-Visual
    c_left = create_card(s7, Inches(0.8), Inches(2.1), pw, ph)
    tf_l = c_left.text_frame
    tf_l.word_wrap = True
    tf_l.margin_left = tf_l.margin_right = tf_l.margin_top = Inches(0.35)
    
    p = tf_l.paragraphs[0]
    p.text = "👁️ พลังของสถาปัตยกรรม 'Pure-Visual'"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(18)
    p.font.bold = True
    p.font.color.rgb = BLUE_ACCENT
    p.space_after = Pt(6)
    
    p = tf_l.add_paragraph()
    p.text = "ตีความและเข้าใจเนื้อหาวิดีโอจากภาพที่เกิดขึ้นจริง โดยไม่พึ่งพาเสียงหรือซับไตเติล"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(12)
    p.font.color.rgb = TEXT_MUTED
    p.space_after = Pt(14)
    
    l_points = [
        ("สากลสำหรับทุกฟุตเทจ (Universal Support):", "ใช้งานได้เท่าเทียมกันทั้งวิดีโอการเรียนการสอน กล้องหน้ารถยนต์ และกล้องวงจรปิดไร้เสียง"),
        ("เข้าใจการกระทำเชิงกายภาพ (Action Understanding):", "ตรวจจับการเคลื่อนไหว การมีปฏิสัมพันธ์ของวัตถุ และการเปลี่ยนผ่านของฉากได้อย่างแม่นยำ"),
        ("อิสระทางภาษาและสำเนียง (Natural Language Mapping):", "จับคู่ความหมายของคำค้นหาภาษาไทย/อังกฤษเข้ากับลักษณะภาพโดยตรง ไม่ติดปัญหาเสียงเพี้ยน"),
        ("ลดความผิดพลาดซ้ำซ้อน (Direct Evidence):", "ใช้ภาพเฟรมเป็นหลักฐานเชิงประจักษ์ (Ground Truth) ไม่มีการตีความผิดจากคำพูดที่ไม่ตรงกับภาพ")
    ]
    for h, b in l_points:
        p = tf_l.add_paragraph()
        p.text = f"• {h} {b}"
        p.font.name = FONT_FAMILY
        p.font.size = Pt(11)
        p.font.color.rgb = TEXT_BODY
        p.space_after = Pt(5)
        
    # Right Card: Local On-Premise
    c_right = create_card(s7, Inches(6.8), Inches(2.1), pw, ph)
    tf_r = c_right.text_frame
    tf_r.word_wrap = True
    tf_r.margin_left = tf_r.margin_right = tf_r.margin_top = Inches(0.35)
    
    p = tf_r.paragraphs[0]
    p.text = "🛡️ พลังของ 'Local On-Premise Execution'"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(18)
    p.font.bold = True
    p.font.color.rgb = EMERALD_ACCENT
    p.space_after = Pt(6)
    
    p = tf_r.add_paragraph()
    p.text = "ติดตั้งและประมวลผลบนเครื่องคอมพิวเตอร์ส่วนบุคคล โดยไม่ส่งข้อมูลขึ้นคลาวด์ภายนอก"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(12)
    p.font.color.rgb = TEXT_MUTED
    p.space_after = Pt(14)
    
    r_points = [
        ("อธิปไตยของข้อมูล 100% (Absolute Privacy):", "วิดีโอและเวกเตอร์ทั้งหมดถูกเก็บรักษาไว้ภายในเครื่อง ปลอดภัยตามกฎหมาย PDPA และความลับองค์กร"),
        ("ต้นทุนระยะยาวเป็นศูนย์ (Zero Recurring API Costs):", "ไม่มีค่าบริการรายเดือน หรือค่าธรรมเนียมต่อชั่วโมง ใช้งานได้ไม่จำกัดครั้งหลังติดตั้ง"),
        ("พร้อมทำงานแบบออฟไลน์ (Offline & Edge Ready):", "ทำงานได้ทันทีโดยไม่ต้องเชื่อมต่ออินเทอร์เน็ต เหมาะกับรถสายตรวจและระบบความปลอดภัยแบบปิด"),
        ("ประสิทธิภาพสูงบนฮาร์ดแวร์ทั่วไป:", "ปรับแต่งให้ทำงานได้อย่างราบรื่นบนการ์ดจอมาตรฐานระดับผู้บริโภค (Consumer GPU 12GB)")
    ]
    for h, b in r_points:
        p = tf_r.add_paragraph()
        p.text = f"• {h} {b}"
        p.font.name = FONT_FAMILY
        p.font.size = Pt(11)
        p.font.color.rgb = TEXT_BODY
        p.space_after = Pt(5)

    # ==========================================
    # SLIDE 8: CONCEPTUAL WORKFLOW (3 STEPS)
    # ==========================================
    s8 = add_blank_slide()
    add_header(s8, "ส่วนที่ 03 — คุณค่าและประโยชน์ของโครงงาน", "แนวคิดการทำงาน 3 สเต็ป: ค้นหาแม่นยำ รวดเร็ว และรู้จริง", "เปลี่ยนคำค้นหาภาษาธรรมชาติให้กลายเป็นช่วงเวลาที่ถูกต้อง [t_start, t_end] ภายในเสี้ยววินาที")
    add_footer(s8, 8)
    
    steps = [
        ("01", "สกัดความเข้าใจจากภาพและฉาก", "Visual Understanding", [
            "ถอดรหัสวิดีโอความเร็วสูงระดับเฟรมภาพ",
            "ตรวจจับการเปลี่ยนฉากเพื่อคัดเลือกคีย์เฟรมสำคัญ และตัดเฟรมซ้ำซ้อนออกกว่า 75%",
            "แปลงข้อมูลภาพให้กลายเป็นเวกเตอร์ความหมายเชิงภาพที่สะท้อนวัตถุและเหตุการณ์"
        ], "มองเห็นและเข้าใจสิ่งที่อยู่ในวิดีโอ", BLUE_ACCENT, BLUE_BG),
        ("02", "ค้นหาแบบไฮบริดสองประสาน", "Hybrid Two-Way Matching", [
            "ค้นหาความคล้ายคลึงของภาพ (Visual Similarity) เพื่อสแกนหาฉากที่ตรงกับคำค้นอย่างรวดเร็ว",
            "เสริมด้วยความเข้าใจบริบทการกระทำ (Action Context) ที่เกิดขึ้นอย่างต่อเนื่องในแต่ละฉาก",
            "ผสานผลลัพธ์ทั้งสองมิติเข้าด้วยกันเพื่อความแม่นยำรอบด้านและครอบคลุมทุกมุมมอง"
        ], "รวมจุดเด่นของภาพและการกระทำ", AMBER_ACCENT, AMBER_BG),
        ("03", "ตีกรอบช่วงเวลาอัจฉริยะ", "Temporal Boundary & Auto-Seek", [
            "เกลี่ยสัญญาณความเกี่ยวข้องตลอดเส้นเวลาเพื่อหาจุดสูงสุดของเหตุการณ์",
            "ตีกรอบจุดเริ่มต้นและจุดสิ้นสุด [t_start, t_end] ที่เป็นเหตุการณ์สมบูรณ์ ไม่ใช่แค่ภาพนิ่งเฟรมเดียว",
            "ปรับเทียบความมั่นใจเพื่อตัดผลลัพธ์หลอกตา และเลื่อนวิดีโอไปยังจุดเกิดเหตุทันที"
        ], "ระบุช่วงเวลาชัดเจน พร้อมเล่นทันที", EMERALD_ACCENT, EMERALD_BG),
    ]
    
    for i, (num, h_thai, h_eng, pts, summary, acc, bg_box) in enumerate(steps):
        x = Inches(0.8 + i * 4.0)
        c = create_card(s8, x, Inches(2.1), Inches(3.7), Inches(4.5))
        tf = c.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = Inches(0.28)
        
        p = tf.paragraphs[0]
        p.text = f"STEP {num}"
        p.font.name = FONT_FAMILY
        p.font.size = Pt(13)
        p.font.bold = True
        p.font.color.rgb = acc
        p.space_after = Pt(2)
        
        p = tf.add_paragraph()
        p.text = h_thai
        p.font.name = FONT_FAMILY
        p.font.size = Pt(15.5)
        p.font.bold = True
        p.font.color.rgb = TEXT_MAIN
        p.space_after = Pt(2)
        
        p = tf.add_paragraph()
        p.text = h_eng
        p.font.name = FONT_FAMILY
        p.font.size = Pt(10.5)
        p.font.color.rgb = TEXT_MUTED
        p.space_after = Pt(10)
        
        for pt in pts:
            p = tf.add_paragraph()
            p.text = f"•  {pt}"
            p.font.name = FONT_FAMILY
            p.font.size = Pt(10.8)
            p.font.color.rgb = TEXT_BODY
            p.space_after = Pt(5)
            
        p = tf.add_paragraph()
        p.text = f"✨ ผลลัพธ์: {summary}"
        p.font.name = FONT_FAMILY
        p.font.size = Pt(10.5)
        p.font.bold = True
        p.font.color.rgb = acc
        p.space_before = Pt(10)

    # ==========================================
    # SLIDE 9: USER EXPERIENCE (UX)
    # ==========================================
    s9 = add_blank_slide()
    add_header(s9, "ส่วนที่ 03 — คุณค่าและประโยชน์ของโครงงาน", "ประสบการณ์ผู้ใช้: เลิกสุ่มหา แต่ชี้เป้าด้วยหลักฐานเชิงประจักษ์", "ออกแบบส่วนต่อประสานให้ผู้ใช้เข้าใจและตัดสินใจได้ทันที โดยไม่ต้องเสียเวลาเดาหรือกรอดูทีละช่วง")
    add_footer(s9, 9)
    
    ux_cards = [
        ("📊", "1-Hz Relevance Heatmap", "แถบแสดงความร้อนแรงของเหตุการณ์ตลอดทั้งคลิป", [
            "สร้างแผนภูมิความเกี่ยวข้องรายวินาทีแสดงผลคู่กับแถบเวลาของวิดีโอ",
            "ผู้ใช้เห็นภาพรวมทั้งคลิปในพริบตาเดียวว่าเหตุการณ์เกิดขึ้นช่วงใดบ้าง",
            "จุดยอดของกราฟ (Peak) สะท้อนช่วงเวลาที่ตรงกับคำค้นหามากที่สุดอย่างชัดเจน"
        ], "เห็นจุดเกิดเหตุทั้งคลิปใน 1 วินาที", BLUE_ACCENT),
        ("🎯", "Instant Auto-Seek & Moment Cards", "กระโดดไปยังช่วงเวลาเป้าหมายได้ในคลิกเดียว", [
            "ระบบแสดงรายการการ์ดเหตุการณ์พร้อมภาพพรีวิวและช่วงเวลาเริ่มต้น-สิ้นสุดชัดเจน",
            "เพียงคลิกที่การ์ด ตัวเล่นวิดีโอจะข้ามไปยังวินาทีที่เกิดเหตุการณ์ทันที (Auto-Seek)",
            "ผู้ใช้สามารถรับชมและตรวจสอบเหตุการณ์ได้ทันท่วงที โดยไม่ต้องลากแถบเวลาเอง"
        ], "คลิกเดียวเปิดดูช่วงสำคัญได้ทันที", EMERALD_ACCENT),
        ("🛡️", "No-Match Hallucination Prevention", "ป้องกันผลลัพธ์หลอกตา มั่นใจได้ 100%", [
            "หากคำค้นหาของผู้ใช้ไม่มีอยู่ในวิดีโอ ระบบจะแจ้งเตือนชัดเจนว่า 'ไม่พบเหตุการณ์'",
            "ไม่สร้างผลลัพธ์เท็จ ไม่เดาสุ่มช่วงเวลา และไม่ทำให้ผู้ใช้เข้าใจผิด",
            "ผ่านการปรับเทียบความเชื่อมั่น (Calibration) ให้มีความแม่นยำสูงถึง 100% ในการระบุสิ่งที่ไม่ตรง"
        ], "ไม่พบคือบอกว่าไม่พบ ไม่กุข้อมูลหลอกผู้ใช้", AMBER_ACCENT),
    ]
    
    for i, (icon, title, sub, pts, tag, acc) in enumerate(ux_cards):
        x = Inches(0.8 + i * 4.0)
        c = create_card(s9, x, Inches(2.1), Inches(3.7), Inches(4.5))
        tf = c.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = Inches(0.28)
        
        p = tf.paragraphs[0]
        p.text = f"{icon} {title}"
        p.font.name = FONT_FAMILY
        p.font.size = Pt(14.5)
        p.font.bold = True
        p.font.color.rgb = TEXT_MAIN
        p.space_after = Pt(2)
        
        p = tf.add_paragraph()
        p.text = sub
        p.font.name = FONT_FAMILY
        p.font.size = Pt(10.5)
        p.font.color.rgb = TEXT_MUTED
        p.space_after = Pt(10)
        
        for pt in pts:
            p = tf.add_paragraph()
            p.text = f"•  {pt}"
            p.font.name = FONT_FAMILY
            p.font.size = Pt(10.8)
            p.font.color.rgb = TEXT_BODY
            p.space_after = Pt(5)
            
        p = tf.add_paragraph()
        p.text = f"💡 จุดเด่น: {tag}"
        p.font.name = FONT_FAMILY
        p.font.size = Pt(10.5)
        p.font.bold = True
        p.font.color.rgb = acc
        p.space_before = Pt(10)

    # ==========================================
    # SLIDE 10: REAL-WORLD APPLICATIONS (สร้างผลกระทบต่อใคร)
    # ==========================================
    s10 = add_blank_slide()
    add_header(s10, "ส่วนที่ 03 — คุณค่าและประโยชน์ของโครงงาน", "กลุ่มผู้ได้รับประโยชน์: โครงงานนี้สร้างความเปลี่ยนแปลงให้กับใคร?", "ตอบโจทย์การใช้งานจริงในหลากหลายมิติ ทั้งการศึกษา องค์กร ความปลอดภัย และอุตสาหกรรมสื่อ")
    add_footer(s10, 10)
    
    apps = [
        ("🎓", "นักเรียน นักศึกษา และอาจารย์ (EdTech)", "การทบทวนบทเรียนและคลังความรู้", "นักศึกษาค้นหาเฉพาะ 'ช่วงที่อาจารย์เฉลยการบ้านข้อ 3' หรือ 'ตอนที่อาจารย์เริ่มเขียนสูตรบนกระดาน' จากคลิปสอน 3 ชั่วโมงได้ในคลิกเดียว ช่วยประหยัดเวลาอ่านหนังสือก่อนสอบอย่างมหาศาล", "ลดเวลาทบทวนบทเรียนได้กว่า 90%", BLUE_ACCENT),
        ("💼", "พนักงานและผู้บริหารในองค์กร (Corporate)", "การค้นหาข้อสรุปและมติการประชุม", "ค้นหาช่วงเวลา 'ตอนที่ฝ่ายขายนำเสนอผลงานประจำไตรมาส' หรือ 'การสาธิตการใช้ซอฟต์แวร์ใหม่' จากวิดีโอบันทึกการประชุมหลายสิบเทป ช่วยให้ติดตามงานและตัดสินใจได้อย่างรวดเร็ว", "เข้าถึงข้อมูลการตัดสินใจได้ทันที", AMBER_ACCENT),
        ("🚓", "งานรักษาความปลอดภัยและการสืบสวน (Security)", "การตรวจจับเหตุการณ์และหลักฐานสำคัญ", "เจ้าหน้าที่สืบสวนค้นหา 'ช่วงที่มีคนถือกระเป๋าสีดำเดินเข้ามา' หรือ 'รถกระบะสีขาวเลี้ยวตัดหน้า' จากฟุตเทจกล้องวงจรปิด/กล้องหน้ารถหลายชั่วโมงได้ทันที เพิ่มโอกาสในการคลี่คลายคดี", "เร่งความเร็วในการหาพยานหลักฐาน", RED_ACCENT),
        ("🎬", "ผู้ผลิตสื่อและนักตัดต่อวิดีโอ (Media Creation)", "การจัดการฟุตเทจและคัดเลือกฉาก B-Roll", "นักตัดต่อค้นหาช็อตที่ต้องการ เช่น 'ฉากพระอาทิตย์กำลังตกดิน' หรือ 'คนกำลังหัวเราะ' จากคลังฟุตเทจดิบขนาดหลายร้อยกิกะไบต์ได้ทันที โดยไม่ต้องเสียเวลากดพรีวิวดูทีละไฟล์", "เพิ่มความเร็วในกระบวนการ Post-Production", EMERALD_ACCENT),
    ]
    
    for (icon, title, sub, desc, tag, acc), (cx, cy) in zip(apps, coords):
        c = create_card(s10, cx, cy, cw, ch)
        tf = c.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = Inches(0.22)
        
        p = tf.paragraphs[0]
        p.text = f"{icon}  {title}"
        p.font.name = FONT_FAMILY
        p.font.size = Pt(14)
        p.font.bold = True
        p.font.color.rgb = TEXT_MAIN
        p.space_after = Pt(1)
        
        p = tf.add_paragraph()
        p.text = sub
        p.font.name = FONT_FAMILY
        p.font.size = Pt(10)
        p.font.color.rgb = TEXT_MUTED
        p.space_after = Pt(4)
        
        p = tf.add_paragraph()
        p.text = desc
        p.font.name = FONT_FAMILY
        p.font.size = Pt(10.5)
        p.font.color.rgb = TEXT_BODY
        p.space_after = Pt(4)
        
        p = tf.add_paragraph()
        p.text = f"🌟 คุณค่า: {tag}"
        p.font.name = FONT_FAMILY
        p.font.size = Pt(9.8)
        p.font.bold = True
        p.font.color.rgb = acc

    # ==========================================
    # SLIDE 11: SUMMARY & WHY THIS MATTERS (Rule of Three)
    # ==========================================
    s11 = add_blank_slide()
    add_header(s11, "บทสรุป — Rule of Three", "สรุปหัวใจสำคัญ: ทำไมเราถึงสร้างระบบนี้ขึ้นมา?", "สามเสาหลักแห่งคุณค่าที่ตอบคำถามว่า 'ทำไมโครงงานนี้จึงคุ้มค่าและจำเป็นต่อการพัฒนา'")
    add_footer(s11, 11)
    
    sum_cards = [
        ("01", "ปลดล็อกเวลาและพลังงานของมนุษย์", "Reclaiming Human Time", [
            "ขจัดภาระการเลื่อนแถบเวลา (Manual Scrubbing) ที่สิ้นเปลืองหลายชั่วโมง",
            "เปลี่ยนการค้นหาที่ยุ่งยากให้กลายเป็นการตอบสนองในเสี้ยววินาที (~380 ms)",
            "ช่วยให้มนุษย์นำเวลาไปโฟกัสกับการคิดวิเคราะห์และการตัดสินใจที่สำคัญกว่า"
        ], BLUE_ACCENT),
        ("02", "ก้าวข้ามขีดจำกัดด้วย Pure-Visual", "Universal Visual Understanding", [
            "ทลายข้อจำกัดของระบบเดิมที่ต้องพึ่งพาเสียงพูดหรือ Metadata ภายนอก",
            "ใช้ได้กับทุกฟุตเทจในชีวิตจริง ทั้ง CCTV ไร้เสียง กล้องหน้ารถ และห้องเรียน",
            "เข้าใจการกระทำเชิงกายภาพและลำดับเวลาจากภาพจริงได้อย่างแม่นยำ"
        ], AMBER_ACCENT),
        ("03", "ปลอดภัยสูงสุดและประหยัดยั่งยืน", "Privacy & Cost Sovereignty", [
            "ประมวลผลบนเครื่องส่วนบุคคล 100% ข้อมูลลับและภาพส่วนตัวไม่รั่วไหล",
            "ไม่มีค่าธรรมเนียมคลาวด์ผูกมัดรายเดือน ต้นทุนการใช้งานระยะยาวเป็นศูนย์",
            "ทำงานได้แม้อยู่ในระบบปิด (Offline) ป้องกันผลลัพธ์หลอกตาได้อย่างน่าเชื่อถือ"
        ], EMERALD_ACCENT),
    ]
    
    for i, (num, h_thai, h_eng, pts, acc) in enumerate(sum_cards):
        x = Inches(0.8 + i * 4.0)
        c = create_card(s11, x, Inches(2.1), Inches(3.7), Inches(3.6))
        tf = c.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = Inches(0.28)
        
        p = tf.paragraphs[0]
        p.text = num
        p.font.name = FONT_FAMILY
        p.font.size = Pt(24)
        p.font.bold = True
        p.font.color.rgb = acc
        p.space_after = Pt(2)
        
        p = tf.add_paragraph()
        p.text = h_thai
        p.font.name = FONT_FAMILY
        p.font.size = Pt(14.5)
        p.font.bold = True
        p.font.color.rgb = TEXT_MAIN
        p.space_after = Pt(1)
        
        p = tf.add_paragraph()
        p.text = h_eng
        p.font.name = FONT_FAMILY
        p.font.size = Pt(10)
        p.font.color.rgb = TEXT_MUTED
        p.space_after = Pt(8)
        
        for pt in pts:
            p = tf.add_paragraph()
            p.text = f"•  {pt}"
            p.font.name = FONT_FAMILY
            p.font.size = Pt(10.5)
            p.font.color.rgb = TEXT_BODY
            p.space_after = Pt(4)
            
    # Bottom callout banner
    banner = s11.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(5.95), Inches(11.733), Inches(0.8))
    banner.fill.solid()
    banner.fill.fore_color.rgb = NAVY_DARK
    banner.line.fill.background()
    tf_b = banner.text_frame
    tf_b.margin_left = Inches(0.3)
    p_b = tf_b.paragraphs[0]
    p_b.text = "🚩 วิสัยทัศน์ของโครงงาน:"
    p_b.font.name = FONT_FAMILY
    p_b.font.size = Pt(11)
    p_b.font.bold = True
    p_b.font.color.rgb = AMBER_ACCENT
    p_b.space_after = Pt(1)
    
    p_b2 = tf_b.add_paragraph()
    p_b2.text = "\"เปลี่ยนข้อมูลวิดีโอความยาวสูง จากภาระในการค้นหา ให้กลายเป็นคลังความรู้และหลักฐานเชิงประจักษ์ที่เข้าถึงได้ทันที\""
    p_b2.font.name = FONT_FAMILY
    p_b2.font.size = Pt(13)
    p_b2.font.bold = True
    p_b2.font.color.rgb = RGBColor(255, 255, 255)

    # ==========================================
    # SLIDE 12: Q&A / CLOSING SLIDE (Matching Page 12 Template)
    # ==========================================
    s12 = add_blank_slide()
    
    card_qa = create_card(s12, Inches(1.5), Inches(1.0), Inches(10.333), Inches(5.5))
    tf_qa = card_qa.text_frame
    tf_qa.word_wrap = True
    tf_qa.margin_left = tf_qa.margin_right = Inches(0.8)
    tf_qa.margin_top = Inches(0.5)
    
    p = tf_qa.paragraphs[0]
    p.text = "💬  ขอบคุณครับ"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = NAVY_SURFACE
    p.space_after = Pt(4)
    
    p = tf_qa.add_paragraph()
    p.text = "ยินดีรับคำถาม ข้อเสนอแนะ และคำแนะนำจากคณะกรรมการทุกท่าน"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(18)
    p.font.color.rgb = AMBER_ACCENT
    p.space_after = Pt(24)
    
    p = tf_qa.add_paragraph()
    p.text = "ระบบสืบค้นและระบุช่วงเวลาในวิดีโอด้วยภาษาธรรมชาติแบบไฮบริดหลายมิติ"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = TEXT_MAIN
    p.space_after = Pt(2)
    
    p = tf_qa.add_paragraph()
    p.text = "Pure-Visual Video Moment Retrieval and Temporal Localization System"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(12)
    p.font.color.rgb = TEXT_MUTED
    p.space_after = Pt(24)
    
    p = tf_qa.add_paragraph()
    p.text = "👥 คณะผู้จัดทำ:  นายแทนคุณ พันธ์นิกลุ (673380301-0)  |  นายศิฆรินทร์ อุปจันทร์ (673380292-5)"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = TEXT_BODY
    p.space_after = Pt(6)
    
    p = tf_qa.add_paragraph()
    p.text = "🎓 อาจารย์ที่ปรึกษา:  รศ. ดร.ชานนท์ เดชสุภา"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = NAVY_SURFACE
    p.space_after = Pt(18)
    
    p = tf_qa.add_paragraph()
    p.text = "สาขาวิชาวิทยาการคอมพิวเตอร์ วิทยาลัยการคอมพิวเตอร์ มหาวิทยาลัยขอนแก่น"
    p.font.name = FONT_FAMILY
    p.font.size = Pt(11.5)
    p.font.color.rgb = TEXT_MUTED
    
    add_footer(s12, 12)
    
    try:
        prs.save(output_path)
        print(f"Presentation saved successfully to {output_path}")
    except PermissionError:
        alt_path = output_path.replace(".pptx", "_new.pptx")
        prs.save(alt_path)
        print(f"[Notice] {output_path} is currently open in PowerPoint/another program.")
        print(f"Saved to alternative file instead: {alt_path}")

if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    target_file = os.path.join(out_dir, "Pure_Visual_VMR_Presentation.pptx")
    create_deck(target_file)
    
    # Also save to workspace root for user's immediate convenience
    root_file = os.path.join(os.path.dirname(out_dir), "Pure_Visual_VMR_Presentation.pptx")
    try:
        shutil.copy2(target_file, root_file)
        print(f"Also copied presentation to root workspace: {root_file}")
    except PermissionError:
        alt_root = root_file.replace(".pptx", "_new.pptx")
        try:
            shutil.copy2(target_file, alt_root)
            print(f"[Notice] Root presentation is open in PowerPoint. Copied to: {alt_root}")
        except Exception as e:
            print(f"Could not copy to root: {e}")
    except Exception as e:
        print(f"Could not copy to root: {e}")
