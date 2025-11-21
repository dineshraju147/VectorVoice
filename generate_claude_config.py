#!/usr/bin/env python3
"""
Helper script to generate Claude Desktop config file.
This script will:
1. Detect your project's absolute path
2. Detect your Python executable
3. Generate the config JSON
4. Show you where to place it
"""

import os
import sys
import json
import platform
from pathlib import Path

def get_project_path():
    """Get absolute path to current project."""
    return os.path.abspath(os.path.dirname(__file__))

def get_python_path():
    """Get Python executable path."""
    return sys.executable

def get_claude_config_path():
    """Get Claude Desktop config file path based on OS."""
    system = platform.system()
    
    if system == "Darwin":  # macOS
        return os.path.expanduser("~/Library/Application Support/Claude/claude_desktop_config.json")
    elif system == "Windows":
        appdata = os.getenv("APPDATA")
        return os.path.join(appdata, "Claude", "claude_desktop_config.json")
    else:  # Linux
        return os.path.expanduser("~/.config/Claude/claude_desktop_config.json")

def generate_config(project_path, python_path):
    """Generate MCP server config."""
    config = {
        "mcpServers": {
            "m5-forecast": {
                "command": python_path,
                "args": ["-m", "mcp_server.server"],
                "cwd": project_path
            }
        }
    }
    return config

def main():
    print("=" * 70)
    print("Claude Desktop MCP Server Config Generator")
    print("=" * 70)
    print()
    
    # Get paths
    project_path = get_project_path()
    python_path = get_python_path()
    claude_config_path = get_claude_config_path()
    
    print("Detected paths:")
    print(f"  Project path: {project_path}")
    print(f"  Python path:  {python_path}")
    print(f"  Config file:  {claude_config_path}")
    print()
    
    # Generate config
    config = generate_config(project_path, python_path)
    
    # Check if config file exists
    config_exists = os.path.exists(claude_config_path)
    
    if config_exists:
        print(f"⚠️  Config file already exists at: {claude_config_path}")
        print()
        print("Options:")
        print("  1. Merge with existing config (recommended)")
        print("  2. Overwrite existing config")
        print("  3. Show config only (don't write)")
        print()
        
        choice = input("Enter choice (1/2/3): ").strip()
        
        if choice == "1":
            # Load existing config
            try:
                with open(claude_config_path, 'r') as f:
                    existing_config = json.load(f)
                
                # Merge
                if "mcpServers" not in existing_config:
                    existing_config["mcpServers"] = {}
                
                existing_config["mcpServers"]["m5-forecast"] = config["mcpServers"]["m5-forecast"]
                config = existing_config
                
                print("✅ Merged with existing config")
            except json.JSONDecodeError:
                print("❌ Error: Existing config file has invalid JSON")
                print("   Please fix it manually or choose option 2 to overwrite")
                return
        elif choice == "2":
            print("⚠️  Will overwrite existing config")
        else:
            print("\n" + "=" * 70)
            print("Generated Config (copy this manually):")
            print("=" * 70)
            print(json.dumps(config, indent=2))
            print()
            print(f"Save to: {claude_config_path}")
            return
    else:
        # Create directory if needed
        config_dir = os.path.dirname(claude_config_path)
        os.makedirs(config_dir, exist_ok=True)
        print(f"📁 Created config directory: {config_dir}")
    
    # Write config
    try:
        with open(claude_config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        print()
        print("✅ Config file written successfully!")
        print()
        print("=" * 70)
        print("Next Steps:")
        print("=" * 70)
        print("1. Completely quit Claude Desktop (not just close window)")
        print("2. Restart Claude Desktop")
        print("3. Wait a few seconds for the server to connect")
        print("4. Test by asking: 'List available items for forecasting'")
        print()
        print("Config file location:")
        print(f"  {claude_config_path}")
        print()
        print("Generated config:")
        print(json.dumps(config, indent=2))
        
    except PermissionError:
        print()
        print("❌ Error: Permission denied")
        print(f"   Cannot write to: {claude_config_path}")
        print()
        print("Please run with appropriate permissions or create the file manually:")
        print()
        print(json.dumps(config, indent=2))
        print()
        print(f"Save to: {claude_config_path}")
    except Exception as e:
        print()
        print(f"❌ Error: {e}")
        print()
        print("Generated config (copy manually):")
        print(json.dumps(config, indent=2))
        print()
        print(f"Save to: {claude_config_path}")

if __name__ == "__main__":
    main()

