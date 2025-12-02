"""
Convert PROCESS_METHODOLOGY.md to DOCX format
"""
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
import re

# Read markdown file
with open('METHODOLOGY_CONCISE.md', 'r', encoding='utf-8') as f:
    content = f.read()

# Create document
doc = Document()

# Set default font
style = doc.styles['Normal']
font = style.font
font.name = 'Calibri'
font.size = Pt(11)

def add_heading(text, level=1):
    """Add heading with custom formatting"""
    # Remove emoji and markdown symbols
    text = re.sub(r'[#📋📊🔍🚀🤖🏗️📈🔄🎯📚🎓]', '', text).strip()
    heading = doc.add_heading(text, level=level)
    return heading

def add_paragraph(text, bold=False, italic=False):
    """Add paragraph with formatting"""
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.size = Pt(11)
    if bold:
        run.bold = True
    if italic:
        run.italic = True
    return p

def add_code_block(code_text):
    """Add code block with monospace font"""
    p = doc.add_paragraph(code_text)
    p.style = 'No Spacing'
    run = p.runs[0]
    run.font.name = 'Courier New'
    run.font.size = Pt(9)
    # Light gray background effect with border
    p.paragraph_format.left_indent = Inches(0.5)
    p.paragraph_format.right_indent = Inches(0.5)
    return p

def add_table_from_markdown(table_lines):
    """Convert markdown table to Word table"""
    # Parse table
    rows = [line.split('|')[1:-1] for line in table_lines if line.strip()]
    rows = [[cell.strip() for cell in row] for row in rows if row]
    
    if len(rows) < 2:
        return
    
    # Remove separator row
    header = rows[0]
    data_rows = [r for r in rows[1:] if not all(set(cell) <= {'-', ' ', ':'} for cell in r)]
    
    if not data_rows:
        return
    
    # Create table
    table = doc.add_table(rows=len(data_rows) + 1, cols=len(header))
    table.style = 'Light Grid Accent 1'
    
    # Header row
    for i, cell_text in enumerate(header):
        cell = table.rows[0].cells[i]
        cell.text = cell_text
        cell.paragraphs[0].runs[0].bold = True
    
    # Data rows
    for i, row in enumerate(data_rows):
        for j, cell_text in enumerate(row):
            table.rows[i + 1].cells[j].text = cell_text
    
    doc.add_paragraph()  # Add spacing after table

# Parse markdown content
lines = content.split('\n')
i = 0
in_code_block = False
code_buffer = []
in_table = False
table_buffer = []

while i < len(lines):
    line = lines[i]
    
    # Skip markdown code fence markers
    if line.strip().startswith('```'):
        if not in_code_block:
            in_code_block = True
            code_buffer = []
        else:
            # End code block
            if code_buffer:
                add_code_block('\n'.join(code_buffer))
            in_code_block = False
            code_buffer = []
        i += 1
        continue
    
    # Handle code blocks
    if in_code_block:
        code_buffer.append(line)
        i += 1
        continue
    
    # Handle tables
    if '|' in line and line.strip().startswith('|'):
        if not in_table:
            in_table = True
            table_buffer = [line]
        else:
            table_buffer.append(line)
        i += 1
        # Check if table ends
        if i >= len(lines) or ('|' not in lines[i] or not lines[i].strip().startswith('|')):
            add_table_from_markdown(table_buffer)
            in_table = False
            table_buffer = []
        continue
    
    # Skip horizontal rules
    if line.strip() == '---':
        doc.add_paragraph()
        i += 1
        continue
    
    # Handle headings
    if line.startswith('# '):
        add_heading(line[2:], level=1)
    elif line.startswith('## '):
        add_heading(line[3:], level=2)
    elif line.startswith('### '):
        add_heading(line[4:], level=3)
    
    # Handle bold text
    elif line.strip().startswith('**') and line.strip().endswith('**'):
        text = line.strip()[2:-2]
        add_paragraph(text, bold=True)
    
    # Handle bullet points
    elif line.strip().startswith('- ') or line.strip().startswith('* '):
        text = re.sub(r'^[-*]\s+', '', line.strip())
        text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)  # Remove bold markers
        p = doc.add_paragraph(text, style='List Bullet')
    
    # Handle numbered lists
    elif re.match(r'^\d+\.\s+', line.strip()):
        text = re.sub(r'^\d+\.\s+', '', line.strip())
        text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
        p = doc.add_paragraph(text, style='List Number')
    
    # Regular paragraphs
    elif line.strip() and not line.strip().startswith('┌') and not line.strip().startswith('│') and not line.strip().startswith('└'):
        # Clean up markdown formatting
        text = line.strip()
        text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)  # Bold
        text = re.sub(r'\*(.*?)\*', r'\1', text)  # Italic
        text = re.sub(r'`(.*?)`', r'\1', text)  # Inline code
        text = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', text)  # Links
        
        if text:
            add_paragraph(text)
    
    i += 1

# Add title page
sections = doc.sections
for section in sections:
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

# Save document
doc.save('METHODOLOGY_CONCISE.docx')
print("✅ Successfully converted to METHODOLOGY_CONCISE.docx")
