/* The tables the "Football" setting leaves out of the lists can still be read by name: by a query that uses both, and by the
   College panel of an NFL player. It runs after 29a, which decides by the listed tables which tabs there are. */
TABLES.has = name => Map.prototype.has.call(TABLES, name) || otherTables.has(name);
TABLES.get = name => Map.prototype.get.call(TABLES, name) ?? otherTables.get(name);
// The shared one knows only the schemas of the listed tables, and College has no bronze table on the public site.
const EVERY_SCHEMA = [...new Set([...DATA.tables, ...otherTables.values()].map(t => t.schema))].join("|");
referencedTables = sql => [...new Set([...sql.matchAll(new RegExp(`\\b(${EVERY_SCHEMA})\\s*\\.\\s*"?([A-Za-z_]\\w*)"?`, "gi"))]
  .map(m => `${m[1].toLowerCase()}.${m[2]}`))].filter(name => TABLES.has(name));
