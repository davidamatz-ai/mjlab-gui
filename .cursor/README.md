# .cursor Directory

This directory contains documentation files to help Cursor AI understand the mjlab codebase and provide better assistance during development.

## Files

### `rules.md`
**Coding standards, conventions, and best practices**
- Code style (2-space indentation, naming conventions)
- Manager-based architecture patterns
- Configuration system guidelines
- Import conventions and type hints
- Development workflow
- Anti-patterns to avoid
- Examples of common patterns

### `memory.md`
**Key facts, decisions, and project knowledge**
- Project identity and core technologies
- Architecture philosophy and design goals
- Technical decisions and their rationale
- Important paths and locations
- Critical constants and defaults
- Environment variables
- Command-line tools
- Known limitations and quirks
- Common patterns and workflows
- Third-party code and licenses
- Performance tips
- Code review checklist

### `architecture.md`
**System design and component relationships**
- High-level system architecture diagram
- Core component descriptions (ManagerBasedEnv, managers, scene, simulation)
- Data flow for environment steps and resets
- Configuration system hierarchy
- Spec configuration system
- Parallel environment execution
- Integration points (RL training, export, visualization)
- Performance considerations
- Extension guides (tasks, robots, managers)
- Error handling and debugging

### `glossary.md`
**Domain-specific terms and concepts**
- Environment & simulation concepts
- MuJoCo-specific terminology
- Manager types and their roles
- Scene & entity concepts
- Configuration system terms
- Observations & actions
- Rewards & terminations
- Physics & contacts
- Training & RL concepts
- Commands & curriculum
- Domain randomization
- Noise models
- Terrains
- Viewing & visualization
- Assets & robots
- Abbreviations and technical terms
- Common variable names
- Related projects

### `quick-reference.md`
**Common commands, code patterns, and snippets**
- Development commands (test, format, build)
- Training and evaluation commands
- Code patterns for common tasks
- Creating custom environments
- Defining rewards and observations
- Creating robot entities
- Domain randomization events
- Spec configurations
- Accessing simulation data
- Coordinate transformations
- Computing rewards
- Detecting contacts
- Debugging tips
- Performance tips
- Common gotchas

## Usage

These files are automatically used by Cursor AI to:
1. Understand project conventions and patterns
2. Generate code that follows mjlab style
3. Provide accurate suggestions and completions
4. Answer questions about the codebase
5. Help debug issues with context-aware assistance

## Maintenance

Keep these files updated as the project evolves:
- **rules.md**: Update when coding conventions change
- **memory.md**: Add new decisions, patterns, or critical information
- **architecture.md**: Update when system design changes
- **glossary.md**: Add new terms as they're introduced
- **quick-reference.md**: Add new patterns and examples

## Structure

```
.cursor/
├── README.md              # This file
├── rules.md              # Coding rules and conventions
├── memory.md             # Project knowledge and facts
├── architecture.md       # System design and components
├── glossary.md          # Terms and definitions
└── quick-reference.md   # Commands and code patterns
```

## For New Contributors

If you're new to mjlab:
1. Start with **memory.md** for project overview
2. Read **architecture.md** to understand system design
3. Refer to **glossary.md** when encountering unfamiliar terms
4. Use **quick-reference.md** for common code patterns
5. Follow **rules.md** for coding standards

## Additional Resources

- **Main README**: `/README.md` - Installation and quick start
- **Documentation**: `/docs/` - Detailed guides
  - `motivation.md` - Why mjlab exists
  - `installation_guide.md` - Setup instructions
  - `migration_guide.md` - Migrating from other frameworks
  - `faq.md` - Frequently asked questions
  - `api/spec_config.md` - Spec configuration API
- **Tests**: `/tests/` - Usage examples and test cases
- **Tasks**: `/src/mjlab/tasks/` - Example task implementations

## Contributing

When contributing new features:
1. Update relevant .cursor files to document new patterns
2. Add new terms to glossary.md
3. Update architecture.md if system design changes
4. Add code examples to quick-reference.md
5. Document decisions in memory.md

This helps maintain consistency and makes it easier for others (and AI assistants) to understand and work with your code.





