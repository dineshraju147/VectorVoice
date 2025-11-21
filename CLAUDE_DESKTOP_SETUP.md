# Step-by-Step Guide: Connecting MCP Server to Claude Desktop

## Prerequisites Checklist

Before starting, ensure you have:
- [ ] Claude Desktop installed and running
- [ ] Python 3.10+ installed
- [ ] MCP SDK installed (`pip install mcp` or `pip install anthropic-mcp`)
- [ ] Trained model files in `model_paths/` directory
- [ ] Processed data file `data/m5_daily_processed.pkl` exists

---

## Step 1: Find Your Claude Desktop Config File

The config file location depends on your operating system:

### macOS
```
~/Library/Application Support/Claude/claude_desktop_config.json
```

**To open it:**
1. Open Finder
2. Press `Cmd + Shift + G` (Go to Folder)
3. Paste: `~/Library/Application Support/Claude`
4. Look for `claude_desktop_config.json`

### Windows
```
%APPDATA%\Claude\claude_desktop_config.json
```

**To open it:**
1. Press `Win + R`
2. Type: `%APPDATA%\Claude`
3. Press Enter
4. Look for `claude_desktop_config.json`

### Linux
```
~/.config/Claude/claude_desktop_config.json
```

**To open it:**
```bash
cd ~/.config/Claude
ls -la claude_desktop_config.json
```

---

## Step 2: Get Your Project's Absolute Path

You need the **absolute path** to your project directory.

### Method 1: Using Terminal/Command Prompt

**macOS/Linux:**
```bash
cd /Users/dineshraju/dinesh_env/git_repos/m5_forecast_dataset
pwd
```

**Windows:**
```cmd
cd C:\path\to\m5_forecast_dataset
cd
```

Copy the output - this is your absolute path.

### Method 2: Using Python

```python
import os
print(os.path.abspath('.'))
```

Run this from your project directory.

**For this project, your path is likely:**
```
/Users/dineshraju/dinesh_env/git_repos/m5_forecast_dataset
```

---

## Step 3: Find Your Python Executable Path

You need to know which Python to use. Try these commands:

### Check Python Path

**macOS/Linux:**
```bash
which python3
# or
which python
```

**Windows:**
```cmd
where python
```

### Test Python Can Run the Server

```bash
cd /Users/dineshraju/dinesh_env/git_repos/m5_forecast_dataset
python -m mcp_server.server
```

If you see import errors, you may need to:
1. Install dependencies: `pip install -e .`
2. Install MCP SDK: `pip install mcp`

**Note:** If the command hangs, that's normal - the server uses stdio. Press Ctrl+C to stop.

---

## Step 4: Create or Edit Claude Desktop Config

### Option A: Config File Doesn't Exist

Create a new file `claude_desktop_config.json` with this content:

```json
{
  "mcpServers": {
    "m5-forecast": {
      "command": "python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/Users/dineshraju/dinesh_env/git_repos/m5_forecast_dataset"
    }
  }
}
```

**Replace the `cwd` path with YOUR absolute path from Step 2.**

### Option B: Config File Already Exists

1. Open the existing `claude_desktop_config.json` file
2. It should look like:
```json
{
  "mcpServers": {
    "existing-server": { ... }
  }
}
```

3. Add the m5-forecast server:
```json
{
  "mcpServers": {
    "existing-server": { ... },
    "m5-forecast": {
      "command": "python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/Users/dineshraju/dinesh_env/git_repos/m5_forecast_dataset"
    }
  }
}
```

**Important:** 
- Replace `/Users/dineshraju/dinesh_env/git_repos/m5_forecast_dataset` with YOUR absolute path
- Use forward slashes `/` even on Windows
- Keep the JSON syntax valid (commas, quotes, etc.)

### Option C: Using Full Python Path (More Reliable)

If `python` doesn't work, use the full path to Python:

**macOS/Linux:**
```json
{
  "mcpServers": {
    "m5-forecast": {
      "command": "/usr/bin/python3",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/Users/dineshraju/dinesh_env/git_repos/m5_forecast_dataset"
    }
  }
}
```

**Windows:**
```json
{
  "mcpServers": {
    "m5-forecast": {
      "command": "C:\\Python\\python.exe",
      "args": ["-m", "mcp_server.server"],
      "cwd": "C:\\path\\to\\m5_forecast_dataset"
    }
  }
}
```

---

## Step 5: Validate JSON Syntax

Before saving, ensure your JSON is valid. You can:

1. **Use an online JSON validator**: https://jsonlint.com/
2. **Use Python:**
```python
import json
with open('claude_desktop_config.json', 'r') as f:
    json.load(f)  # Will raise error if invalid
print("JSON is valid!")
```

---

## Step 6: Save and Restart Claude Desktop

1. **Save** the config file
2. **Completely quit** Claude Desktop (not just close the window)
   - macOS: Right-click icon in dock → Quit
   - Windows: Close all windows, check Task Manager
3. **Restart** Claude Desktop
4. Wait a few seconds for the server to connect

---

## Step 7: Verify Connection

### Check 1: Look for Connection Status

In Claude Desktop, you should see:
- MCP server connection indicator (varies by version)
- No error messages about the server

### Check 2: Test with a Query

Try asking Claude:

```
List all available items for forecasting
```

If the server is connected, Claude should:
1. Use the `get_available_items` tool
2. Return a list of items with their metadata

### Check 3: Check Claude Desktop Logs

**macOS:**
```bash
tail -f ~/Library/Logs/Claude/claude_desktop.log
```

**Windows:**
Check: `%APPDATA%\Claude\logs\`

Look for:
- ✅ "Model loaded successfully"
- ✅ "MCP server connected"
- ❌ Any error messages

---

## Step 8: Troubleshooting

### Problem: "Command not found" or "python: command not found"

**Solution:**
1. Use full path to Python in config:
```json
"command": "/usr/bin/python3"
```

2. Or create an alias/use `python3` instead of `python`

### Problem: "Module not found: mcp_server"

**Solution:**
1. Ensure you're in the project directory
2. Install in editable mode:
```bash
cd /Users/dineshraju/dinesh_env/git_repos/m5_forecast_dataset
pip install -e .
```

3. Verify Python can import:
```python
python -c "import mcp_server; print('OK')"
```

### Problem: "MCP SDK not installed"

**Solution:**
```bash
pip install mcp
# or
pip install anthropic-mcp
```

### Problem: "Model not found" or "Data not found"

**Solution:**
1. Check files exist:
```bash
ls model_paths/m5_enhanced_model.pth
ls model_paths/m5_enhanced_metadata.pkl
ls data/m5_daily_processed.pkl
```

2. If missing, run:
```bash
python train.py  # To train model
# Or run preprocessor to generate data
```

### Problem: Server connects but tools don't work

**Solution:**
1. Check Claude Desktop logs for errors
2. Test tools directly in Python:
```python
from mcp_server.tools import get_available_items
result = get_available_items(limit=5)
print(result)
```

### Problem: Config file not being read

**Solution:**
1. Verify file location is correct
2. Check file permissions (should be readable)
3. Ensure JSON syntax is valid
4. Try renaming to `claude_desktop_config.json` (exact name)

### Problem: "cwd" path issues on Windows

**Solution:**
Use forward slashes or escaped backslashes:
```json
"cwd": "C:/path/to/m5_forecast_dataset"
# or
"cwd": "C:\\path\\to\\m5_forecast_dataset"
```

---

## Step 9: Test All Tools

Once connected, test each tool:

### Test 1: Get Available Items
```
Show me 10 available items for forecasting
```

### Test 2: Generate Forecast
```
Forecast sales for store 0, item 0 for the next 6 months
```

### Test 3: Visualize Forecast
```
Create a visualization plot for store 0, item 0
```

---

## Complete Example Config

Here's a complete example for macOS:

```json
{
  "mcpServers": {
    "m5-forecast": {
      "command": "python3",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/Users/dineshraju/dinesh_env/git_repos/m5_forecast_dataset",
      "env": {
        "PYTHONPATH": "/Users/dineshraju/dinesh_env/git_repos/m5_forecast_dataset"
      }
    }
  }
}
```

---

## Quick Reference: Config File Locations

| OS | Path |
|---|---|
| macOS | `~/Library/Application Support/Claude/claude_desktop_config.json` |
| Windows | `%APPDATA%\Claude\claude_desktop_config.json` |
| Linux | `~/.config/Claude/claude_desktop_config.json` |

---

## Still Having Issues?

1. **Check Python environment**: Ensure Claude Desktop uses the same Python as your terminal
2. **Check file paths**: All paths must be absolute
3. **Check permissions**: Config file must be readable
4. **Check logs**: Look for specific error messages
5. **Test manually**: Run `python -m mcp_server.server` to see errors

---

## Success Indicators

You'll know it's working when:
- ✅ Claude Desktop shows MCP server as connected
- ✅ You can ask "List available items" and get results
- ✅ Forecast queries return JSON data
- ✅ No error messages in logs

Good luck! 🚀


