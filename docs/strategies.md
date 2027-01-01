# Import and change a strategy

Open **Strategies**. **Library** lists built-in rules and local copies. **Add a strategy** opens **Import/Export**.

1. For a starting point, open a built-in rule in **Library** and press **Duplicate**. To move settings between copies, use **Export**, then paste that Compass JSON into **Import/Export** and import it. The JSON must be `compass-strategy` version 1 and refer to a rule the engine already has.
2. For Pine or Python, select the language, give the script a name, paste the text and fill in the source, author and licence where known. Press **Save in the Library**. The entry appears under **Saved scripts**. **Build this** marks it for a builder. Running or translating that script requires a code change.
3. For an executable copy, open **Optimization**, choose the strategy and set smallest/largest average minute range and smallest average minute volume. Each field can have up to four comma-separated alternate values. **Reset to default** fills the field. Press **Save**. Use **Reset all filters to default** to restore the full set.
4. Confirm the licence with **Approve** when required. An import starts off. Approval keeps it off until you turn on **Training** in **Library**. After a settings edit, a copy can require approval again. Check **Model Selection → Next round** to see which rules are selected.
5. Rename a local copy with **Edit name and description** and **Save**. Use **Archive** to move an entry out of the active library and **Restore** to bring it back. The separate **Demo** switch on supported built-in rules has its own confirmation. Some Live modes also follow that switch. Read the confirmation before changing it.

A blank or malformed paste is refused with a message. The editor accepts up to 100,000 characters, and an unknown rule cannot be enabled through an import. Entry logic, exits and scoring come from code. To add an executable rule, add the entry dispatch, register its allowed settings and exits, then add a synthetic-bar test that exercises the rule through the engine.

Code. [Import checks](../dashboard/strategy_import.py), [library and approval](../dashboard/strategy_manager.py), [page controls](../dashboard/strategy_manager.js), [entry dispatch](../engine/strategies/entry_signals.py), [rule catalog](../engine/learning/strategy_registry.py), [choices](../engine/learning/strategy_choices.py), [signal tests](../tests/engine/strategies/test_strategy_signals.py).

## Screenshots

Select a picture to see the full page.

### Import and export

| Wide | Phone |
| --- | --- |
| <a href="screenshots/strategy-import-1440.png"><img src="screenshots/top/strategy-import-1440.png" width="560" alt="Import and export at 1440 pixels"></a> | <a href="screenshots/strategy-import-390.png"><img src="screenshots/top/strategy-import-390.png" width="156" alt="Import and export at 390 pixels"></a> |
