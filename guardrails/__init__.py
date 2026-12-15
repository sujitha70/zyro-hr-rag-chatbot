"""Small, dependency-free safety helpers used by the Zyro HR assistant.

Three jobs, one folder:

* ``pii``         - hide emails, phone numbers and Indian ID numbers before
                    anything is logged or sent to the language model.
* ``injection``   - screen the user's text for prompt-injection attempts.
* ``tool_policy`` - keep a per-session allowlist of tools and check every
                    tool argument against a JSON schema before it is used.
* ``audit``       - write blocked attempts to a JSON-lines log.

Nothing in here calls the internet or a paid service, so it is easy to read
and easy to demo.
"""
