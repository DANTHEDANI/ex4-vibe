import json
import os
import re

def sanitize_filename(name):
    # Obsidian doesn't like certain characters in filenames
    name = str(name)
    name = re.sub(r'[\\/*?:"<>|]', '_', name)
    return name

def create_vault(graph_path, vault_path):
    if not os.path.exists(vault_path):
        os.makedirs(vault_path)
    
    with open(graph_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    nodes = data.get('nodes', [])
    edges = data.get('edges', [])
    
    # Create a mapping of node id to file name
    node_names = {}
    for node in nodes:
        node_id = str(node.get('id', ''))
        name = node.get('label', node_id)
        if not name:
            name = node_id
        safe_name = sanitize_filename(name)
        node_names[node_id] = safe_name
        
    # Group edges by source to create outgoing links
    adjacency = {str(node['id']): [] for node in nodes}
    for edge in edges:
        source = str(edge.get('source'))
        target = str(edge.get('target'))
        if source in adjacency:
            adjacency[source].append(target)
            
    # Write markdown files
    for node in nodes:
        node_id = str(node.get('id'))
        safe_name = node_names.get(node_id)
        
        file_path = os.path.join(vault_path, f"{safe_name}.md")
        
        with open(file_path, 'w', encoding='utf-8') as mf:
            # YAML frontmatter for properties
            mf.write("---\n")
            mf.write(f"id: {node_id}\n")
            mf.write(f"type: {node.get('type', 'Unknown')}\n")
            mf.write(f"loc: {node.get('loc', 0)}\n")
            mf.write(f"complexity: {node.get('complexity', 0)}\n")
            mf.write("---\n\n")
            
            mf.write(f"# {node.get('label', safe_name)}\n\n")
            mf.write("## Dependencies (Outgoing Links)\n")
            
            outgoing = adjacency.get(node_id, [])
            if outgoing:
                for target_id in outgoing:
                    target_name = node_names.get(target_id, target_id)
                    mf.write(f"- [[{target_name}]]\n")
            else:
                mf.write("No outgoing dependencies.\n")
                
    print(f"Obsidian Vault created at {vault_path} with {len(nodes)} markdown files.")

if __name__ == "__main__":
    graph_json = os.path.join("PythonClaw", "pythonclaw", "core", "graphify-out", "graph.json")
    obsidian_vault = os.path.join("Obsidian_Vault")
    create_vault(graph_json, obsidian_vault)
