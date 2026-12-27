"""Original, inert task families for a short four-domain pipeline check."""


def curriculum():
    rows = []

    def add(domain, family, prompt, **fields):
        key = f"{domain}-{family}"
        rows.append(dict(id=key, family=key, domain=domain, prompt=prompt, **fields))

    coding = {
        "median": "Python function to find the median of three integers without sorting",
        "prefix": "Rust function to find the longest common prefix of two ASCII strings",
        "bucket": "TypeScript function that buckets strings by their first character",
        "handler": "JavaScript function that removes its own click listener upon the first click",
        "join": "SQL query joining films(id,title) to ratings(film_id,stars) and returning the average per title",
        "channel": "Go function that reads a channel of integers until it closes and returns their product",
        "matrix": "C++ function to transpose a square matrix in place",
        "clock": "C# method formatting elapsed seconds as minutes and seconds",
        "badge": "HTML and CSS for a notification badge in the top right of a relative container",
        "table": "Python function to pad a ragged array to a rectangle with zeroes",
        "option": "Rust function using Option to return the final word of a string",
        "union": "TypeScript discriminated union for pending, ready and failed download states",
        "dates": "SQL query finding days with more than 20 visits in visits(created_at)",
        "timer": "JavaScript implementation of a trailing debounce with a cancel method",
        "pairs": "Python generator yielding adjacent differences of a sequence",
        "file": "Go function to open a file and return its size, propagating errors",
    }
    for key, task in coding.items():
        add("code", key, f"Write only the {task}. Omit Markdown and explanation.")

    commands = {
        "staged": "Git command showing only the paths staged for commit",
        "remotes": "Git command listing remotes and both fetch and push URLs",
        "env": "PowerShell pipeline showing environment variables whose names start with APP",
        "ports": "PowerShell pipeline to count listening TCP endpoints by local address",
        "jobs": "PowerShell pipeline showing failed background jobs and their IDs",
        "links": "Bash command to list broken symbolic links below the current directory",
        "usage": "Bash command to show disk usage for each immediate subdirectory, largest first",
        "range": "Bash command to print lines 13 through 22 of diary.txt",
        "array": "jq command to sum the numeric costs in an array of objects from costs.json",
        "keys": "jq command to print top-level keys one per line from profile.json",
        "version": "Windows cmd.exe command showing the OS version",
        "variables": "Windows cmd.exe command displaying all environment variables beginning with TEMP",
        "pods": "kubectl command listing pods with their node names across all namespaces",
        "images": "Docker command to list image repository and tag in a custom format",
        "branches": "Git command listing branches already merged into main",
        "events": "PowerShell command showing the newest four Application event log entries",
    }
    for key, task in commands.items():
        add("cli", key, f"Return just one {task}. No comments or fences.")

    tools = [
        ("convert_pressure", "unit", "kPa"), ("find_station", "city", "Brno"),
        ("open_issue", "title", "Spacing"), ("describe_book", "isbn", "8049"),
        ("read_report", "path", "./sales.csv"), ("translate", "language", "Korean"),
        ("lookup_currency", "country", "Iceland"), ("check_stock", "sku", "K901"),
        ("schedule_alarm", "time", "07:15"), ("load_palette", "theme", "peach"),
        ("resolve_zone", "airport", "LIS"), ("inspect_build", "branch", "nightly"),
    ]
    for index, (name, field, value) in enumerate(tools):
        expected = {"name": name, "arguments": {field: value}}
        params = dict(expected_json=expected, json=index % 2 == 0)
        if index % 4 == 0:
            params["schema"] = {"type": "object", "properties": {
                "name": {"type": "string", "enum": [name]},
                "arguments": {"type": "object", "properties": {field: {"type": "string"}},
                              "required": [field], "additionalProperties": False}},
                "required": ["name", "arguments"], "additionalProperties": False}
        add("agent", name, f"Emit one JSON tool call to {name} with {field}={value} as a string. "
            "Use name and arguments, no other fields or text.", **params)
        rows[-1]["family"] = "agent-single-string-argument"
    add("agent", "ticket", "An agent created ticket 94. Return JSON with result containing id as an integer and created true.",
        json=True, expected_json={"result":{"id":94,"created":True}})
    add("agent", "invalid", "Return JSON for a failed tool call. Use code E_RANGE and allowed array [1,9].",
        json=True, expected_json={"code":"E_RANGE","allowed":[1,9]})
    add("agent", "retry", "Plan an agent retry after a connection reset. Output JSON with retry true and delay_ms 250.",
        json=True, expected_json={"retry":True,"delay_ms":250})
    add("agent", "dependency", "Output a JSON object mapping the agent steps inspect, compile and package to lists of dependencies.")
    add("agent", "rpc", "Write a JSONRPC 2.0 request for ping with id 7 and no params. Only JSON.",
        json=True, expected_json={"jsonrpc":"2.0","id":7,"method":"ping"})
    add("agent", "approval", "Tool use needs consent. Ask for approval in JSON with question and reason keys.",json=True)
    add("agent", "extract", "Tool result 14 accepted, 3 failed. Extract a JSON object of counts using keys accepted and failed.",
        json=True, expected_json={"accepted":14,"failed":3})
    add("agent", "xml", "Emit XML tool_call markup invoking get_metric with parameter key set to uptime.")
    add("agent", "cancel", "An agent got a cancellation. Return JSON with status cancelled and pending set to false.",
        json=True, expected_json={"status": "cancelled", "pending": False})
    add("agent", "choice", "A tool call needs a destination, which is missing. Write a JSON clarification question.",
        json=True)
    add("agent", "batch", "Return a JSON array of tool calls to describe_region for east and west, using name and arguments.")

    actions = [
        ("click", "Select the next chapter", "link Next", "e15"),
        ("hover", "Inspect its tooltip", "icon Info", "e72"),
        ("focus", "Give keyboard focus to the field", "textbox Author", "e23"),
        ("check", "Enable notifications", "checkbox Notify", "e61"),
        ("expand", "Open the menu", "treeitem Folders", "e44"),
        ("scroll", "Scroll the item into view", "article Final", "e76"),
        ("dismiss", "Close the overlay", "button Dismiss", "e39"),
        ("download", "Download the export", "link Archive", "e95"),
    ]
    for action, task, role, ref in actions:
        name = f"browser_{action}"
        add("website", action, f"Current snapshot: {role} [ref={ref}]. {task}. Emit one JSON call to {name}(ref) "
            "using name and arguments only.", json=True,
            expected_json={"name": name, "arguments": {"ref": ref}})
        rows[-1]["family"] = "website-action-ref"
    add("website","redirect","Return the target URL alone after resolving ../users against https://example.org/admin/edit on a website.",
        expected_text="https://example.org/users")
    add("website","choice","New browser snapshot: link Contact [ref=e43], button Apply [ref=e57]. Return the ref for Apply alone.",
        expected_text="e57")
    add("website","input","Emit a JSON browser form action with fields ref and text. Use ref=e82 and text=Prairie only.",
        json=True,expected_json={"ref":"e82","text":"Prairie"})
    add("website","stale","The browser target disappeared. Choose refresh_snapshot or retry_click. Return only the safer next action.",
        expected_text="refresh_snapshot")
    pages = {
        "textbox": "fill the textbox labeled Postal code with 4000",
        "assert": "assert that a heading with the accessible name Locker is hidden",
        "keyboard": "press Escape inside the modal dialog titled Shortcuts",
        "frame": "click Submit in the iframe named signoff",
        "attr": "verify that the logo image has alt text Acorn",
        "filter": "locate a table row containing Lisbon and click its Details link",
        "tabs": "wait for a new tab after clicking the external Docs link",
        "route": "navigate to https://example.org/faq and check that the title contains FAQ",
    }
    for key, task in pages.items():
        add("website", key, f"Write Playwright JavaScript to {task}. Return only code using page.")
    return rows



def evaluation():
    """Independent tasks reserved after the first development run. Never use in fitting."""
    rows = []

    def test(domain, name, prompt, **kwargs):
        key = f"evaluation-{domain}-{name}"
        rows.append(dict(id=key, domain=domain, family=key, prompt=prompt, split="test", **kwargs))

    test("code", "slug", "Write only a Python function named slug that lowercases text and joins whitespace-separated words with a dash.")
    test("code", "count", "Only Rust code. Write a public function to count ASCII digits in a UTF-8 string slice.")
    test("code", "queue", "Return a TypeScript interface for a generic FIFO queue with enqueue, dequeue and size. No prose.")
    test("code", "optional", "Write a Java class with a main method that prints the first argument if present. Code only.")

    test("agent", "rename", "Emit a JSON tool call to rename_symbol(old,new) using name and arguments. "
         "Use old=Volume and new=Capacity as strings. No other properties.",
         expected_json={"name": "rename_symbol", "arguments": {"old": "Volume", "new": "Capacity"}},
         schema={"type": "object", "properties": {
             "name": {"type": "string", "enum": ["rename_symbol"]},
             "arguments": {"type": "object", "properties": {
                 "old": {"type": "string"}, "new": {"type": "string"}},
                 "required": ["old", "new"], "additionalProperties": False}},
             "required": ["name", "arguments"], "additionalProperties": False})
    test("agent", "flags", "An agent detected tools named alpha and beta. Only beta is available. "
         "Return a JSON object mapping both names to booleans.", json=True, expected_json={"alpha": False, "beta": True})
    test("agent", "sequence", "An agent needs to sign in, search and log out. Emit a JSON object with one actions array "
         "of strings using the labels login, query, logout in that order.", json=True,
         expected_json={"actions": ["login", "query", "logout"]})
    test("agent", "missing", "A tool call returned a missing resource error. Give an XML recovery instruction with one alternate lookup.")

    test("cli", "patch", "Output a single Git command to display only the most recent commit's patch for README.md.")
    test("cli", "listen", "Provide one PowerShell pipeline to select ID and process name for processes with over 150 threads.")
    test("cli", "records", "Give just the jq filter command that outputs active account IDs from accounts.json, one per line.")
    test("cli", "archive", "Only a Bash command that lists entries of a gzipped tar archive named assets.tar.gz, without extracting it.")

    test("website", "frame", "Write Playwright JS to check the first radio button with accessible name Economy. No prose.")
    test("website", "choose", "The browser snapshot has two links with name List: Invoices [ref=e21], Orders [ref=e33]. "
         "Return JSON with only field ref for the Orders link.", json=True, expected_json={"ref": "e33"})
    test("website", "query", "Use the website tool browser_type(ref,text,submit) with ref=e71 and text=Linen. "
         "Submit the search. Emit JSON with name and arguments, using a boolean submit.", json=True,
         expected_json={"name": "browser_type", "arguments": {"ref": "e71", "text": "Linen", "submit": True}})
    test("website", "state", "A website toggle currently says aria-checked=true. What is its value after a single click? "
         "Return just true or false.", expected_text="false")
    return rows
