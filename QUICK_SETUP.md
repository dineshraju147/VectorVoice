# Quick Setup - Connect MCP Server to Claude Desktop

## 🚀 Fastest Method (Automated)

Run this helper script:

```bash
python3 generate_claude_config.py
```

This will:
- ✅ Detect your paths automatically
- ✅ Generate the config file
- ✅ Place it in the correct location
- ✅ Merge with existing config if needed

Then:
1. **Quit Claude Desktop completely**
2. **Restart Claude Desktop**
3. **Test**: Ask "List available items for forecasting"

---

## 📝 Manual Method (Step-by-Step)

### Step 1: Find Config File Location

**macOS:**
```
~/Library/Application Support/Claude/claude_desktop_config.json
```

**Windows:**
```
%APPDATA%\Claude\claude_desktop_config.json
```

**Linux:**
```
~/.config/Claude/claude_desktop_config.json
```

### Step 2: Get Your Project Path

Run this in your terminal:
```bash
cd /Users/dineshraju/dinesh_env/git_repos/m5_forecast_dataset
pwd
```

Copy the output (your absolute path).

### Step 3: Create/Edit Config File

**If file doesn't exist**, create it with:

```json
{
  "mcpServers": {
    "m5-forecast": {
      "command": "python3",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/Users/dineshraju/dinesh_env/git_repos/m5_forecast_dataset"
    }
  }
}
```

**Replace the `cwd` path with YOUR path from Step 2!**

**If file exists**, add `"m5-forecast"` to the `mcpServers` object.

### Step 4: Restart Claude Desktop

1. **Quit completely** (not just close window)
2. **Restart**
3. Wait a few seconds

### Step 5: Test

Ask Claude:
```
List available items for forecasting
```

---

## ✅ Success Checklist

- [ ] Config file created/updated
- [ ] Absolute path used (not relative)
- [ ] JSON syntax is valid
- [ ] Claude Desktop restarted
- [ ] Can query "List available items"

---

## 🔧 Troubleshooting

**"Command not found"**
→ Use full Python path: `"/usr/bin/python3"` instead of `"python3"`

**"Module not found"**
→ Run: `pip install -e .` in project directory

**"MCP SDK not installed"**
→ Run: `pip install mcp`

**Server not connecting**
→ Check logs, verify paths are absolute, ensure JSON is valid

---

## 📚 Full Documentation

- **Detailed guide**: `CLAUDE_DESKTOP_SETUP.md`
- **MCP server docs**: `README_MCP.md`
- **Quick start**: `MCP_QUICKSTART.md`

---

**Your Project Path:**
```
/Users/dineshraju/dinesh_env/git_repos/m5_forecast_dataset
```

**Your Python Path:**
```
/Users/dineshraju/.pyenv/shims/python3
```

Use these in your config file! 🎯

