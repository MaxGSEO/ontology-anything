//! Source code to a graph of modules, classes, functions, calls and imports, with a
//! small tokenizer and a scope tracker per language family (indentation for Python,
//! braces for JavaScript, TypeScript, Rust, Go and Java). Deterministic: the same file
//! always gives the same facts, and no model reads it.

use std::collections::{HashMap, HashSet};

use tracing::{debug, info};

use crate::graph::Graph;
use crate::structured::Lang;
use crate::Locator;

/// Files longer than this are cut; the rest is reported in a warning.
const MAX_SOURCE_CHARS: usize = 4 << 20;

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Id(String),
    Str(String),
    P(char),
}

#[derive(Debug, Clone)]
struct T {
    tok: Tok,
    line: u32,
    /// First token on its line.
    first: bool,
    /// Indent (columns) of the line the token is on.
    indent: u32,
}

impl T {
    fn id(&self) -> Option<&str> {
        match &self.tok {
            Tok::Id(s) => Some(s),
            _ => None,
        }
    }
    fn is(&self, c: char) -> bool {
        self.tok == Tok::P(c)
    }
    fn is_id(&self, s: &str) -> bool {
        matches!(&self.tok, Tok::Id(x) if x == s)
    }
}

fn tokenize(src: &str, lang: Lang) -> Vec<T> {
    let cs: Vec<char> = src.chars().collect();
    let n = cs.len();
    let mut out: Vec<T> = Vec::new();
    let (mut i, mut line, mut indent) = (0usize, 1u32, 0u32);
    let mut line_start = true;
    let mut seen_on_line = false;
    let hash_comment = lang == Lang::Python;
    let push = |out: &mut Vec<T>, tok: Tok, line: u32, seen: &mut bool, indent: u32| {
        out.push(T {
            tok,
            line,
            first: !*seen,
            indent,
        });
        *seen = true;
    };
    while i < n {
        let c = cs[i];
        if c == '\n' {
            line += 1;
            indent = 0;
            line_start = true;
            seen_on_line = false;
            i += 1;
            continue;
        }
        if c == ' ' || c == '\t' || c == '\r' || c == '\u{feff}' {
            if line_start {
                indent += if c == '\t' { 4 } else { 1 };
            }
            i += 1;
            continue;
        }
        line_start = false;
        // Comments.
        if hash_comment && c == '#' {
            while i < n && cs[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if !hash_comment && c == '/' && i + 1 < n && cs[i + 1] == '/' {
            while i < n && cs[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if !hash_comment && c == '/' && i + 1 < n && cs[i + 1] == '*' {
            i += 2;
            while i < n && !(cs[i] == '*' && i + 1 < n && cs[i + 1] == '/') {
                if cs[i] == '\n' {
                    line += 1;
                }
                i += 1;
            }
            i = (i + 2).min(n);
            continue;
        }
        // Rust raw strings r"..", r#".."#, br#".."#.
        if lang == Lang::Rust && (c == 'r' || (c == 'b' && i + 1 < n && cs[i + 1] == 'r')) {
            let mut j = i + if c == 'b' { 2 } else { 1 };
            let mut hashes = 0;
            while j < n && cs[j] == '#' {
                hashes += 1;
                j += 1;
            }
            let prev_ident = i > 0 && (cs[i - 1].is_alphanumeric() || cs[i - 1] == '_');
            if j < n && cs[j] == '"' && !prev_ident && (hashes > 0 || j == i + 1 || c == 'b') {
                let start_line = line;
                j += 1;
                let mut s = String::new();
                loop {
                    if j >= n {
                        break;
                    }
                    if cs[j] == '"' && (0..hashes).all(|k| j + 1 + k < n && cs[j + 1 + k] == '#') {
                        j += 1 + hashes;
                        break;
                    }
                    if cs[j] == '\n' {
                        line += 1;
                    }
                    s.push(cs[j]);
                    j += 1;
                }
                push(&mut out, Tok::Str(s), start_line, &mut seen_on_line, indent);
                i = j;
                continue;
            }
        }
        // Rust lifetimes and char literals.
        if lang == Lang::Rust && c == '\'' {
            let close = if i + 2 < n && cs[i + 1] == '\\' {
                cs[i + 2..].iter().take(12).position(|&x| x == '\'')
            } else if i + 2 < n && cs[i + 2] == '\'' {
                Some(0)
            } else {
                None
            };
            match close {
                Some(k) => {
                    let end = if cs[i + 1] == '\\' { i + 2 + k } else { i + 2 };
                    push(&mut out, Tok::P('0'), line, &mut seen_on_line, indent);
                    i = end + 1;
                }
                None => i += 1, // lifetime: the name follows as an ident
            }
            continue;
        }
        // Strings.
        let quote = match c {
            '"' => true,
            '\'' => lang != Lang::Rust,
            '`' => matches!(lang, Lang::JavaScript | Lang::TypeScript | Lang::Go),
            _ => false,
        };
        if quote {
            let start_line = line;
            let triple = (lang == Lang::Python || (lang == Lang::Java && c == '"'))
                && i + 2 < n
                && cs[i + 1] == c
                && cs[i + 2] == c;
            let mut j = i + if triple { 3 } else { 1 };
            let mut s = String::new();
            while j < n {
                let d = cs[j];
                if d == '\\' && !(c == '`' && lang == Lang::Go) {
                    if j + 1 < n {
                        if cs[j + 1] == '\n' {
                            line += 1;
                        }
                        s.push(cs[j + 1]);
                    }
                    j += 2;
                    continue;
                }
                if triple {
                    if d == c && j + 2 < n && cs[j + 1] == c && cs[j + 2] == c {
                        j += 3;
                        break;
                    }
                } else if d == c {
                    j += 1;
                    break;
                }
                if d == '\n' {
                    if !triple && c != '`' && lang != Lang::Rust {
                        // Unterminated single-line string: stop at the line end.
                        break;
                    }
                    line += 1;
                }
                s.push(d);
                j += 1;
            }
            push(&mut out, Tok::Str(s), start_line, &mut seen_on_line, indent);
            i = j;
            continue;
        }
        if c.is_alphabetic() || c == '_' || (c == '$' && lang != Lang::Rust) {
            let mut j = i;
            while j < n && (cs[j].is_alphanumeric() || cs[j] == '_' || cs[j] == '$') {
                j += 1;
            }
            let s: String = cs[i..j].iter().collect();
            push(&mut out, Tok::Id(s), line, &mut seen_on_line, indent);
            i = j;
            continue;
        }
        if c.is_ascii_digit() {
            let mut j = i;
            while j < n && (cs[j].is_alphanumeric() || cs[j] == '_' || cs[j] == '.') {
                j += 1;
            }
            push(&mut out, Tok::P('0'), line, &mut seen_on_line, indent);
            i = j;
            continue;
        }
        push(&mut out, Tok::P(c), line, &mut seen_on_line, indent);
        i += 1;
    }
    out
}

#[derive(Debug, Clone)]
struct Def {
    /// Local name: `greet`, `Greeter.greet`, `outer.inner`.
    local: String,
    kind: &'static str,
    /// `class`, `struct`, `trait`, `interface`, `enum`, `function`, `method`.
    sub: &'static str,
    /// Class local name for a method; outer function for a nested function.
    parent: Option<String>,
    line: u32,
}

#[derive(Debug, Clone)]
struct Call {
    python_scopes: Vec<String>,
    /// Local name of the calling function; `None` at module level.
    from: Option<String>,
    /// Class whose method holds the call.
    class: Option<String>,
    /// Receiver variable of a Go method (`r` in `func (r *T) M()`).
    recv: Option<String>,
    /// `a.b` in `a.b.name(...)`; `?` when the receiver is an expression.
    qual: Option<String>,
    name: String,
    line: u32,
}

#[derive(Debug, Clone)]
struct Import {
    scope: String,
    target: String,
    /// Names the import binds to `target` itself (`np` for `import numpy as np`).
    aliases: Vec<String>,
    /// Names imported from it (`join` for `from os.path import join`), with local alias.
    names: Vec<(String, String)>,
    line: u32,
}

#[derive(Debug, Clone)]
struct Inherit {
    class: String,
    parent: String,
    rel: &'static str,
    line: u32,
}

#[derive(Default)]
struct Parsed {
    python_locals: HashMap<String, HashSet<String>>,
    defs: Vec<Def>,
    calls: Vec<Call>,
    imports: Vec<Import>,
    inherits: Vec<Inherit>,
    package: Option<String>,
}

impl Parsed {
    fn def(
        &mut self,
        local: String,
        kind: &'static str,
        sub: &'static str,
        parent: Option<String>,
        line: u32,
    ) {
        if self.defs.iter().any(|d| d.local == local && d.kind == kind) {
            return;
        }
        self.defs.push(Def {
            local,
            kind,
            sub,
            parent,
            line,
        });
    }
}

const CALL_KEYWORDS: &[&str] = &[
    "if",
    "for",
    "while",
    "switch",
    "catch",
    "return",
    "sizeof",
    "typeof",
    "match",
    "loop",
    "else",
    "do",
    "try",
    "synchronized",
    "assert",
    "await",
    "yield",
    "in",
    "not",
    "and",
    "or",
    "lambda",
    "print",
    "elif",
    "with",
    "except",
    "def",
    "class",
    "fn",
    "func",
    "function",
    "throw",
    "delete",
    "void",
    "super",
    "import",
    "require",
    "defer",
    "go",
    "select",
    "case",
    "use",
    "impl",
    "where",
    "as",
    "is",
    "instanceof",
    "constructor",
    "self",
    "this",
    "Self",
];

#[derive(Debug, Clone)]
enum Scope {
    Class(String),
    Func {
        local: String,
        class: Option<String>,
        recv: Option<String>,
    },
    Other,
}

struct Frame {
    scope: Scope,
    /// Brace depth inside the scope (C-like) or the header's indent (Python).
    level: u32,
}

fn enclosing(stack: &[Frame]) -> (Option<String>, Option<String>, Option<String>) {
    let mut func = None;
    let mut class = None;
    let mut recv = None;
    for f in stack.iter().rev() {
        match &f.scope {
            Scope::Func {
                local,
                class: c,
                recv: r,
            } => {
                if func.is_none() {
                    func = Some(local.clone());
                    if class.is_none() {
                        class = c.clone();
                    }
                    recv = r.clone();
                }
            }
            Scope::Class(c) => {
                if class.is_none() {
                    class = Some(c.clone());
                }
                break;
            }
            Scope::Other => {}
        }
    }
    (func, class, recv)
}

/// Where a new definition goes: a method of the innermost class, a nested function of
/// the innermost function, or the top level.
fn placement(stack: &[Frame], name: &str) -> (String, &'static str, Option<String>) {
    match stack
        .iter()
        .rev()
        .find(|f| !matches!(f.scope, Scope::Other))
    {
        Some(Frame {
            scope: Scope::Class(c),
            ..
        }) => (format!("{c}.{name}"), "Method", Some(c.clone())),
        Some(Frame {
            scope: Scope::Func { local, .. },
            ..
        }) => (format!("{local}.{name}"), "Function", Some(local.clone())),
        _ => (name.to_string(), "Function", None),
    }
}

/// The dotted (or `::`) receiver chain before the call name at `i`.
fn qualifier(t: &[T], i: usize) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    let mut j = i;
    loop {
        if j >= 1 && t[j - 1].is('.') {
            j -= 1;
        } else if j >= 2 && t[j - 1].is(':') && t[j - 2].is(':') {
            j -= 2;
        } else {
            break;
        }
        match j.checked_sub(1).map(|k| &t[k]) {
            Some(p) if p.id().is_some() => {
                parts.push(p.id().unwrap().to_string());
                j -= 1;
            }
            Some(_) => {
                parts.push("?".to_string());
                break;
            }
            None => break,
        }
    }
    if parts.is_empty() {
        return None;
    }
    parts.reverse();
    Some(parts.join("."))
}

fn record_call(p: &mut Parsed, t: &[T], i: usize, stack: &[Frame], lang: Lang) {
    let Some(name) = t[i].id() else { return };
    let keyword = if lang == Lang::Python {
        matches!(
            name,
            "if" | "while"
                | "for"
                | "return"
                | "and"
                | "or"
                | "not"
                | "in"
                | "is"
                | "await"
                | "yield"
                | "with"
                | "assert"
                | "except"
                | "elif"
                | "lambda"
                | "as"
                | "from"
                | "import"
                | "else"
                | "del"
                | "raise"
        )
    } else {
        CALL_KEYWORDS.contains(&name)
    };
    if keyword {
        return;
    }
    if i > 0
        && matches!(
            t[i - 1].id(),
            Some("def" | "fn" | "func" | "function" | "new" | "class")
        )
    {
        return;
    }
    let (from, class, recv) = enclosing(stack);
    p.calls.push(Call {
        python_scopes: if lang == Lang::Python {
            python_scopes(stack).map(str::to_owned).collect()
        } else {
            Vec::new()
        },
        from,
        class,
        recv,
        qual: qualifier(t, i),
        name: name.to_string(),
        line: t[i].line,
    });
}

/// Index of the token after the bracket group opening at `i` (`(`, `[`, `{` or `<`).
fn skip_group(t: &[T], i: usize) -> usize {
    let (open, close) = match t.get(i).map(|x| &x.tok) {
        Some(Tok::P('(')) => ('(', ')'),
        Some(Tok::P('[')) => ('[', ']'),
        Some(Tok::P('{')) => ('{', '}'),
        Some(Tok::P('<')) => ('<', '>'),
        _ => return i,
    };
    let mut depth = 0i32;
    let mut j = i;
    while j < t.len() {
        if t[j].is(open) {
            depth += 1;
        } else if t[j].is(close) {
            depth -= 1;
            if depth == 0 {
                return j + 1;
            }
        } else if open == '<' && (t[j].is(';') || t[j].is('{')) {
            return j;
        }
        j += 1;
    }
    j
}

/// A dotted name starting at `i`: (`a.b.c`, index after it).
fn dotted(t: &[T], mut i: usize, sep_colons: bool) -> (String, usize) {
    let mut s = String::new();
    while let Some(id) = t.get(i).and_then(T::id) {
        s.push_str(id);
        i += 1;
        if t.get(i).is_some_and(|x| x.is('.')) && t.get(i + 1).and_then(T::id).is_some() {
            s.push('.');
            i += 1;
        } else if sep_colons
            && t.get(i).is_some_and(|x| x.is(':'))
            && t.get(i + 1).is_some_and(|x| x.is(':'))
            && t.get(i + 2).and_then(T::id).is_some()
        {
            s.push_str("::");
            i += 2;
        } else {
            break;
        }
    }
    (s, i)
}

// ---------------------------------------------------------------------------------------
// Python
// ---------------------------------------------------------------------------------------

// A method closes over enclosing functions, skipping the containing class namespace.
fn python_scopes(stack: &[Frame]) -> impl Iterator<Item = &str> {
    stack
        .iter()
        .rev()
        .enumerate()
        .filter_map(|(depth, f)| match &f.scope {
            Scope::Func { local, .. } => Some(local.as_str()),
            Scope::Class(c) if depth == 0 => Some(c.as_str()),
            _ => None,
        })
        .chain(std::iter::once(""))
}

fn python_parameters(t: &[T], open: usize) -> HashSet<String> {
    let mut names = HashSet::new();
    if !t.get(open).is_some_and(|x| x.is('(')) {
        return names;
    }
    let mut i = open + 1;
    let mut start = true;
    while let Some(token) = t.get(i) {
        if token.is(')') {
            break;
        }
        if start {
            if let Some(name) = token.id() {
                names.insert(name.to_owned());
            }
        }
        if !token.is('*') {
            start = token.is(',');
        }
        i = if token.is('(') || token.is('[') || token.is('{') {
            skip_group(t, i)
        } else {
            i + 1
        };
    }
    names
}

fn parse_python(t: &[T]) -> Parsed {
    let mut p = Parsed::default();
    let mut stack: Vec<Frame> = Vec::new();
    let mut paren = 0i32;
    let mut i = 0;
    while i < t.len() {
        let tk = &t[i];
        if tk.first && paren == 0 {
            while stack.last().is_some_and(|f| f.level >= tk.indent) {
                stack.pop();
            }
        }
        match &tk.tok {
            Tok::P('(' | '[' | '{') => paren += 1,
            Tok::P(')' | ']' | '}') => paren = (paren - 1).max(0),
            _ => {}
        }
        let stmt_start = tk.first || (i > 0 && t[i - 1].is(';'));
        match tk.id() {
            Some("def") if t.get(i + 1).and_then(T::id).is_some() => {
                let name = t[i + 1].id().unwrap().to_string();
                let (local, kind, parent) = placement(&stack, &name);
                p.python_locals
                    .insert(local.clone(), python_parameters(t, i + 2));
                let class = match kind {
                    "Method" => parent.clone(),
                    _ => None,
                };
                p.def(
                    local.clone(),
                    kind,
                    if kind == "Method" {
                        "method"
                    } else {
                        "function"
                    },
                    parent,
                    tk.line,
                );
                stack.push(Frame {
                    scope: Scope::Func {
                        local,
                        class,
                        recv: None,
                    },
                    level: tk.indent,
                });
                i += 2;
                continue;
            }
            Some("class") if t.get(i + 1).and_then(T::id).is_some() => {
                let name = t[i + 1].id().unwrap().to_string();
                let (local, _, _) = placement(&stack, &name);
                p.def(local.clone(), "Class", "class", None, tk.line);
                let mut j = i + 2;
                if t.get(j).is_some_and(|x| x.is('(')) {
                    let end = skip_group(t, j);
                    j += 1;
                    while j < end.saturating_sub(1) {
                        if t[j].id().is_some() && !t.get(j + 1).is_some_and(|x| x.is('=')) {
                            let (base, k) = dotted(t, j, false);
                            if base != "object" {
                                p.inherits.push(Inherit {
                                    class: local.clone(),
                                    parent: base,
                                    rel: "EXTENDS",
                                    line: tk.line,
                                });
                            }
                            j = k;
                        } else {
                            j += 1;
                        }
                    }
                    j = end;
                }
                stack.push(Frame {
                    scope: Scope::Class(local),
                    level: tk.indent,
                });
                i = j;
                continue;
            }
            Some("import") if stmt_start => {
                let mut j = i + 1;
                loop {
                    let (target, k) = dotted(t, j, false);
                    if target.is_empty() {
                        break;
                    }
                    j = k;
                    let mut aliases = vec![target.split('.').next().unwrap_or("").to_string()];
                    if t.get(j).is_some_and(|x| x.is_id("as")) {
                        if let Some(a) = t.get(j + 1).and_then(T::id) {
                            aliases = vec![a.to_string()];
                            j += 2;
                        }
                    }
                    p.imports.push(Import {
                        scope: python_scopes(&stack).next().unwrap_or("").to_owned(),
                        target,
                        aliases,
                        names: Vec::new(),
                        line: tk.line,
                    });
                    if t.get(j).is_some_and(|x| x.is(',')) {
                        j += 1;
                    } else {
                        break;
                    }
                }
                i = j;
                continue;
            }
            Some("from") if stmt_start => {
                let mut j = i + 1;
                let mut target = String::new();
                while t.get(j).is_some_and(|x| x.is('.')) {
                    target.push('.');
                    j += 1;
                }
                let (name, k) = dotted(t, j, false);
                target.push_str(&name);
                j = k;
                if !t.get(j).is_some_and(|x| x.is_id("import")) || target.is_empty() {
                    i += 1;
                    continue;
                }
                j += 1;
                let paren_list = t.get(j).is_some_and(|x| x.is('('));
                if paren_list {
                    j += 1;
                }
                let mut names = Vec::new();
                while let Some(n) = t.get(j).and_then(T::id) {
                    let mut alias = n.to_string();
                    j += 1;
                    if t.get(j).is_some_and(|x| x.is_id("as")) {
                        if let Some(a) = t.get(j + 1).and_then(T::id) {
                            alias = a.to_string();
                            j += 2;
                        }
                    }
                    names.push((n.to_string(), alias));
                    if t.get(j).is_some_and(|x| x.is(',')) {
                        j += 1;
                    } else {
                        break;
                    }
                }
                if t.get(j).is_some_and(|x| x.is('*')) {
                    j += 1;
                }
                p.imports.push(Import {
                    scope: python_scopes(&stack).next().unwrap_or("").to_owned(),
                    target,
                    aliases: Vec::new(),
                    names,
                    line: tk.line,
                });
                i = j;
                continue;
            }
            Some(name) if stmt_start && t.get(i + 1).is_some_and(|x| x.is('=')) => {
                let scope = python_scopes(&stack).next().unwrap_or("");
                p.python_locals
                    .entry(scope.to_owned())
                    .or_default()
                    .insert(name.to_owned());
            }
            Some(_) if t.get(i + 1).is_some_and(|x| x.is('(')) => {
                record_call(&mut p, t, i, &stack, Lang::Python)
            }
            _ => {}
        }
        i += 1;
    }
    p
}

// ---------------------------------------------------------------------------------------
// Brace languages
// ---------------------------------------------------------------------------------------

struct Brace<'a> {
    t: &'a [T],
    lang: Lang,
    p: Parsed,
    stack: Vec<Frame>,
    depth: u32,
    pending: Option<Scope>,
    /// Token indexes consumed as definition names, so they are not read as calls.
    def_names: HashSet<usize>,
}

impl Brace<'_> {
    fn class_body(&self) -> Option<String> {
        match self.stack.last() {
            Some(Frame {
                scope: Scope::Class(c),
                level,
            }) if *level == self.depth => Some(c.clone()),
            _ => None,
        }
    }

    fn func(
        &mut self,
        i: usize,
        name: &str,
        line: u32,
        recv_class: Option<(String, Option<String>)>,
    ) {
        self.def_names.insert(i);
        let (local, kind, parent, class, recv) = match recv_class {
            Some((c, r)) => (format!("{c}.{name}"), "Method", Some(c.clone()), Some(c), r),
            None => {
                let (local, kind, parent) = placement(&self.stack, name);
                let class = (kind == "Method").then(|| parent.clone()).flatten();
                (local, kind, parent, class, None)
            }
        };
        if let Some(c) = &class {
            if !self
                .p
                .defs
                .iter()
                .any(|d| d.kind == "Class" && &d.local == c)
            {
                self.p.def(c.clone(), "Class", "type", None, line);
            }
        }
        self.p.def(
            local.clone(),
            kind,
            if kind == "Method" {
                "method"
            } else {
                "function"
            },
            parent,
            line,
        );
        self.pending = Some(Scope::Func { local, class, recv });
    }

    fn class(&mut self, i: usize, name: &str, sub: &'static str, line: u32) -> String {
        self.def_names.insert(i);
        let local = match self.class_body() {
            Some(c) => format!("{c}.{name}"),
            None => name.to_string(),
        };
        self.p.def(local.clone(), "Class", sub, None, line);
        self.pending = Some(Scope::Class(local.clone()));
        local
    }

    fn import(
        &mut self,
        target: String,
        aliases: Vec<String>,
        names: Vec<(String, String)>,
        line: u32,
    ) {
        if target.is_empty() {
            return;
        }
        self.p.imports.push(Import {
            scope: String::new(),
            target,
            aliases,
            names,
            line,
        });
    }

    fn run(mut self) -> Parsed {
        let t = self.t;
        let mut i = 0;
        while i < t.len() {
            let tk = &t[i];
            match &tk.tok {
                Tok::P('{') => {
                    self.depth += 1;
                    let scope = self.pending.take().unwrap_or(Scope::Other);
                    self.stack.push(Frame {
                        scope,
                        level: self.depth,
                    });
                    i += 1;
                    continue;
                }
                Tok::P('}') => {
                    if self.stack.last().is_some_and(|f| f.level == self.depth) {
                        self.stack.pop();
                    }
                    self.depth = self.depth.saturating_sub(1);
                    i += 1;
                    continue;
                }
                Tok::P(';') => {
                    self.pending = None;
                    i += 1;
                    continue;
                }
                _ => {}
            }
            let prev_dot = i > 0 && t[i - 1].is('.');
            let next = i + 1;
            let consumed = match (self.lang, tk.id()) {
                (_, None) => None,
                (_, Some(_)) if prev_dot => None,
                (Lang::Rust, Some(kw)) => self.rust(i, kw),
                (Lang::Go, Some(kw)) => self.go(i, kw),
                (Lang::Java, Some(kw)) => self.java(i, kw),
                (Lang::JavaScript | Lang::TypeScript, Some(kw)) => self.js(i, kw),
                (Lang::C | Lang::Cpp, Some(kw)) => self.c_cpp(i, kw),
                (Lang::CSharp, Some(kw)) => self.csharp(i, kw),
                (Lang::Kotlin, Some(kw)) => self.kotlin(i, kw),
                (Lang::Swift, Some(kw)) => self.swift(i, kw),
                (Lang::Python, _) => None,
            };
            if let Some(j) = consumed {
                i = j.max(i + 1);
                continue;
            }
            if tk.id().is_some()
                && !self.def_names.contains(&i)
                && t.get(next).is_some_and(|x| x.is('('))
            {
                record_call(&mut self.p, t, i, &self.stack, self.lang);
            }
            i += 1;
        }
        self.p
    }

    fn rust(&mut self, i: usize, kw: &str) -> Option<usize> {
        let t = self.t;
        let line = t[i].line;
        match kw {
            "use" => {
                let mut j = i + 1;
                let mut path = String::new();
                let mut names = Vec::new();
                while j < t.len() && !t[j].is(';') {
                    match &t[j].tok {
                        Tok::P('{') => {
                            let end = skip_group(t, j);
                            let mut k = j + 1;
                            while k < end {
                                if let Some(n) = t[k].id() {
                                    let alias = if t.get(k + 1).is_some_and(|x| x.is_id("as")) {
                                        let a = t.get(k + 2).and_then(T::id).unwrap_or(n);
                                        k += 2;
                                        a.to_string()
                                    } else {
                                        n.to_string()
                                    };
                                    if n != "self" {
                                        names.push((n.to_string(), alias));
                                    }
                                }
                                k += 1;
                            }
                            j = end;
                            continue;
                        }
                        Tok::Id(s) if s == "as" => {
                            if let Some(a) = t.get(j + 1).and_then(T::id) {
                                let last = path.rsplit("::").next().unwrap_or("").to_string();
                                names.push((last, a.to_string()));
                            }
                            j += 2;
                            continue;
                        }
                        Tok::Id(s) => path.push_str(s),
                        Tok::P(':') => path.push(':'),
                        Tok::P('*') => {}
                        _ => {}
                    }
                    j += 1;
                }
                let path = path.trim_end_matches(':').to_string();
                // `use a::b::C;` imports C from module a::b.
                let (target, names) = if names.is_empty() {
                    match path.rsplit_once("::") {
                        Some((m, last)) => {
                            (m.to_string(), vec![(last.to_string(), last.to_string())])
                        }
                        None => (path.clone(), Vec::new()),
                    }
                } else {
                    (path, names)
                };
                self.import(target, Vec::new(), names, line);
                Some(j + 1)
            }
            "fn" => {
                let name = t.get(i + 1).and_then(T::id)?.to_string();
                self.func(i + 1, &name, line, None);
                Some(i + 2)
            }
            "struct" | "enum" | "union" | "trait" => {
                let name = t.get(i + 1).and_then(T::id)?.to_string();
                let sub = match kw {
                    "trait" => "trait",
                    "enum" => "enum",
                    _ => "struct",
                };
                self.class(i + 1, &name, sub, line);
                if kw != "trait" {
                    // Struct bodies hold fields, not methods.
                    self.pending = Some(Scope::Other);
                }
                Some(i + 2)
            }
            "impl" => {
                let mut j = i + 1;
                if t.get(j).is_some_and(|x| x.is('<')) {
                    j = skip_group(t, j);
                }
                let read_ty = |j: usize| -> (String, usize) {
                    let (mut name, mut k) = dotted(t, j, true);
                    if t.get(k).is_some_and(|x| x.is('<')) {
                        k = skip_group(t, k);
                    }
                    if let Some(last) = name.rsplit("::").next() {
                        name = last.to_string();
                    }
                    (name, k)
                };
                let (a, k) = read_ty(j);
                if a.is_empty() {
                    return None;
                }
                let (class, k) = if t.get(k).is_some_and(|x| x.is_id("for")) {
                    let (b, k2) = read_ty(k + 1);
                    if !b.is_empty() {
                        self.p.inherits.push(Inherit {
                            class: b.clone(),
                            parent: a,
                            rel: "IMPLEMENTS",
                            line,
                        });
                    }
                    (b, k2)
                } else {
                    (a, k)
                };
                if !self
                    .p
                    .defs
                    .iter()
                    .any(|d| d.kind == "Class" && d.local == class)
                {
                    self.p.def(class.clone(), "Class", "type", None, line);
                }
                self.pending = Some(Scope::Class(class));
                Some(k)
            }
            _ => {
                // `name!(...)` is a macro, not a call.
                if t.get(i + 1).is_some_and(|x| x.is('!')) {
                    return Some(i + 2);
                }
                None
            }
        }
    }

    fn go(&mut self, i: usize, kw: &str) -> Option<usize> {
        let t = self.t;
        let line = t[i].line;
        match kw {
            "package" if self.depth == 0 => {
                self.p.package = t.get(i + 1).and_then(T::id).map(str::to_string);
                Some(i + 2)
            }
            "import" if self.depth == 0 => {
                let mut j = i + 1;
                let one = |j: usize, this: &mut Self| -> usize {
                    let (alias, k) = match (&t[j].tok, t.get(j + 1).map(|x| &x.tok)) {
                        (Tok::Id(a), Some(Tok::Str(_))) => (Some(a.clone()), j + 1),
                        (Tok::P('.' | '_'), Some(Tok::Str(_))) => (None, j + 1),
                        _ => (None, j),
                    };
                    if let Tok::Str(path) = &t[k].tok {
                        let last = path.rsplit('/').next().unwrap_or(path).to_string();
                        this.import(
                            path.clone(),
                            vec![alias.unwrap_or(last)],
                            Vec::new(),
                            t[k].line,
                        );
                        return k + 1;
                    }
                    j + 1
                };
                if t.get(j).is_some_and(|x| x.is('(')) {
                    j += 1;
                    while j < t.len() && !t[j].is(')') {
                        j = one(j, self);
                    }
                    Some(j + 1)
                } else if j < t.len() {
                    Some(one(j, self))
                } else {
                    None
                }
            }
            "func" => {
                let mut j = i + 1;
                let mut recv = None;
                if t.get(j).is_some_and(|x| x.is('(')) {
                    let end = skip_group(t, j);
                    let ids: Vec<&str> = t[j + 1..end.saturating_sub(1)]
                        .iter()
                        .filter_map(T::id)
                        .collect();
                    let ty = ids.last().map(|s| s.to_string());
                    let var = (ids.len() >= 2).then(|| ids[0].to_string());
                    recv = ty.map(|ty| (ty, var));
                    j = end;
                }
                let name = t.get(j).and_then(T::id)?.to_string();
                self.func(j, &name, line, recv);
                Some(j + 1)
            }
            "type" => {
                let name = t.get(i + 1).and_then(T::id)?.to_string();
                let sub = match t.get(i + 2).and_then(T::id) {
                    Some("struct") => "struct",
                    Some("interface") => "interface",
                    _ => return Some(i + 2),
                };
                self.class(i + 1, &name, sub, line);
                if sub == "struct" {
                    self.pending = Some(Scope::Other);
                }
                Some(i + 3)
            }
            _ => None,
        }
    }

    fn java(&mut self, i: usize, kw: &str) -> Option<usize> {
        let t = self.t;
        let line = t[i].line;
        match kw {
            "package" if self.depth == 0 => {
                let (pkg, k) = dotted(t, i + 1, false);
                self.p.package = Some(pkg);
                Some(k)
            }
            "import" if self.depth == 0 => {
                let mut j = i + 1;
                if t.get(j).is_some_and(|x| x.is_id("static")) {
                    j += 1;
                }
                let (path, k) = dotted(t, j, false);
                let star =
                    t.get(k).is_some_and(|x| x.is('.')) && t.get(k + 1).is_some_and(|x| x.is('*'));
                if star {
                    self.import(path, Vec::new(), Vec::new(), line);
                } else if let Some((pkg, last)) = path.rsplit_once('.') {
                    self.import(
                        pkg.to_string(),
                        Vec::new(),
                        vec![(last.to_string(), last.to_string())],
                        line,
                    );
                }
                Some(k)
            }
            "class" | "interface" | "enum" | "record" => {
                let name = t.get(i + 1).and_then(T::id)?.to_string();
                let sub = match kw {
                    "interface" => "interface",
                    "enum" => "enum",
                    _ => "class",
                };
                let local = self.class(i + 1, &name, sub, line);
                self.heritage(i + 2, &local, line);
                Some(i + 2)
            }
            _ => self.member(i),
        }
    }

    /// Colon-separated base types (`: public Base, Iface` or `: Base, Proto`) up to `{`.
    fn colon_heritage(&mut self, mut j: usize, class: &str, line: u32) {
        let t = self.t;
        // A declaration that ends without `{` or `;` (Kotlin `class User(val n: String)`,
        // Swift `struct Point`) must not borrow the next line's `: Parent`: the search
        // stops at a line that starts another declaration.
        let next_decl = |k: usize| {
            t[k].first
                && (t[k].is('@')
                    || t[k].id().is_some_and(|id| {
                        matches!(
                            id,
                            "class"
                                | "interface"
                                | "object"
                                | "struct"
                                | "enum"
                                | "record"
                                | "protocol"
                                | "extension"
                                | "actor"
                                | "fun"
                                | "func"
                                | "val"
                                | "var"
                                | "let"
                                | "data"
                                | "sealed"
                                | "abstract"
                                | "open"
                                | "final"
                                | "internal"
                                | "typealias"
                                | "import"
                                | "package"
                                | "namespace"
                                | "using"
                                | "annotation"
                                | "inline"
                                | "value"
                                | "companion"
                                | "override"
                                | "static"
                                | "public"
                                | "private"
                                | "protected"
                                | "fileprivate"
                                | "template"
                                | "typedef"
                                | "void"
                                | "def"
                        )
                    }))
        };
        while j < t.len() && !t[j].is('{') && !t[j].is(';') && !next_decl(j) {
            if t[j].is('<') || t[j].is('(') {
                j = skip_group(t, j);
                continue;
            }
            if t[j].is(':') && !t.get(j + 1).is_some_and(|x| x.is(':')) {
                j += 1;
                while j < t.len() && !t[j].is('{') && !t[j].is(';') && !next_decl(j) {
                    if t[j].is(':') && t.get(j + 1).is_some_and(|x| x.is(':')) {
                        j += 2;
                        continue;
                    }
                    if let Some(id) = t[j].id() {
                        if matches!(id, "public" | "private" | "protected" | "virtual" | "where") {
                            if id == "where" {
                                break;
                            }
                            j += 1;
                            continue;
                        }
                        let (name, mut k) = dotted(t, j, true);
                        let parent = name
                            .rsplit("::")
                            .next()
                            .unwrap_or(&name)
                            .rsplit('.')
                            .next()
                            .unwrap_or(&name)
                            .to_string();
                        if !parent.is_empty() {
                            self.p.inherits.push(Inherit {
                                class: class.to_string(),
                                parent,
                                rel: "EXTENDS",
                                line,
                            });
                        }
                        while k < t.len() && (t[k].is('<') || t[k].is('(')) {
                            k = skip_group(t, k);
                        }
                        if t.get(k).is_some_and(|x| x.is_id("by")) {
                            k += 1;
                            while k < t.len()
                                && !t[k].is(',')
                                && !t[k].is('{')
                                && !t[k].is(';')
                                && !t[k].first
                            {
                                if t[k].is('<') || t[k].is('(') {
                                    k = skip_group(t, k);
                                    continue;
                                }
                                k += 1;
                            }
                        }
                        if t.get(k).is_some_and(|x| x.is(',')) {
                            j = k + 1;
                            continue;
                        }
                        break;
                    }
                    break;
                }
                break;
            }
            if t[j].is('@') {
                j += 1;
                if t.get(j).and_then(T::id).is_some() {
                    j += 1;
                    if t.get(j).is_some_and(|x| x.is('(')) {
                        j = skip_group(t, j);
                    }
                }
                continue;
            }
            if t[j].id().is_some_and(|id| {
                matches!(
                    id,
                    "final"
                        | "constructor"
                        | "public"
                        | "private"
                        | "protected"
                        | "internal"
                        | "expect"
                        | "actual"
                )
            }) {
                j += 1;
                continue;
            }
            break;
        }
    }

    fn c_cpp(&mut self, i: usize, kw: &str) -> Option<usize> {
        let t = self.t;
        let line = t[i].line;
        // `#include "foo.h"` or `#include <stdio.h>`
        if kw == "include" && i > 0 && t[i - 1].is('#') {
            if let Some(Tok::Str(s)) = t.get(i + 1).map(|x| &x.tok) {
                let target = s.clone();
                self.import(target, Vec::new(), Vec::new(), line);
                return Some(i + 2);
            }
            if t.get(i + 1).is_some_and(|x| x.is('<')) {
                let mut j = i + 2;
                let mut hdr = String::new();
                while j < t.len() && !t[j].is('>') && t[j].line == line {
                    match &t[j].tok {
                        Tok::Id(s) => hdr.push_str(s),
                        Tok::P(c) => hdr.push(*c),
                        Tok::Str(s) => hdr.push_str(s),
                    }
                    j += 1;
                }
                if !hdr.is_empty() {
                    self.import(hdr, Vec::new(), Vec::new(), line);
                }
                return Some(j + 1);
            }
            return Some(i + 1);
        }
        match kw {
            "class" | "struct" | "enum" => {
                let mut j = i + 1;
                if kw == "enum" && t.get(j).is_some_and(|x| x.is_id("class")) {
                    j += 1;
                }
                let name = t.get(j).and_then(T::id)?.to_string();
                // Ignore forward declarations (`class Foo;`) or variable declarations (`struct Foo x;`).
                let mut k = j + 1;
                while k < t.len() && k < j + 24 && !t[k].is('{') && !t[k].is(';') {
                    k += 1;
                }
                if !t.get(k).is_some_and(|x| x.is('{')) {
                    return None;
                }
                let sub = match kw {
                    "struct" => "struct",
                    "enum" => "enum",
                    _ => "class",
                };
                let local = self.class(j, &name, sub, line);
                self.colon_heritage(j + 1, &local, line);
                Some(j + 1)
            }
            _ => {
                // C/C++ free function or out-of-line method (`Class::method(...) {`) or in-class method.
                if let Some(m) = self.member(i) {
                    return Some(m);
                }
                if self.class_body().is_some() || CALL_KEYWORDS.contains(&kw) {
                    return None;
                }
                if i > 0 && t[i - 1].is('#') {
                    return None;
                }
                // Check for `Class::method(` or `func(` at top/namespace level (not inside another function).
                let inside_func = self
                    .stack
                    .iter()
                    .any(|f| matches!(f.scope, Scope::Func { .. }));
                if inside_func || !t.get(i + 1).is_some_and(|x| x.is('(')) {
                    return None;
                }
                let end = skip_group(t, i + 1);
                let mut k = end;
                while k < t.len() && k < end + 20 {
                    if t[k].is('{') {
                        break;
                    }
                    if t[k].is(';') || t[k].is('=') || t[k].is('}') || t[k].is(',') {
                        return None;
                    }
                    k += 1;
                }
                if !t.get(k).is_some_and(|x| x.is('{')) {
                    return None;
                }
                let owner =
                    if i >= 3 && t[i - 1].is(':') && t[i - 2].is(':') && t[i - 3].id().is_some() {
                        let cls = t[i - 3].id().unwrap().to_string();
                        Some((cls, None))
                    } else {
                        None
                    };
                self.func(i, kw, line, owner);
                Some(i + 1)
            }
        }
    }

    fn csharp(&mut self, i: usize, kw: &str) -> Option<usize> {
        let t = self.t;
        let line = t[i].line;
        match kw {
            "namespace" if self.depth == 0 => {
                let (ns, k) = dotted(t, i + 1, false);
                self.p.package = Some(ns);
                Some(k)
            }
            "using" if self.depth == 0 => {
                let mut j = i + 1;
                if t.get(j).is_some_and(|x| x.is_id("static")) {
                    j += 1;
                }
                let (path, k) = dotted(t, j, false);
                if !path.is_empty() {
                    self.import(path, Vec::new(), Vec::new(), line);
                }
                Some(k)
            }
            "class" | "interface" | "struct" | "record" | "enum" => {
                let name = t.get(i + 1).and_then(T::id)?.to_string();
                let sub = match kw {
                    "interface" => "interface",
                    "struct" => "struct",
                    "enum" => "enum",
                    _ => "class",
                };
                let local = self.class(i + 1, &name, sub, line);
                self.colon_heritage(i + 2, &local, line);
                Some(i + 2)
            }
            _ => self.member(i),
        }
    }

    fn kotlin(&mut self, i: usize, kw: &str) -> Option<usize> {
        let t = self.t;
        let line = t[i].line;
        match kw {
            "package" if self.depth == 0 => {
                let (pkg, k) = dotted(t, i + 1, false);
                self.p.package = Some(pkg);
                Some(k)
            }
            "import" if self.depth == 0 => {
                let (path, k) = dotted(t, i + 1, false);
                if let Some((pkg, last)) = path.rsplit_once('.') {
                    let alias = if t.get(k).is_some_and(|x| x.is_id("as")) {
                        t.get(k + 1).and_then(T::id).unwrap_or(last)
                    } else {
                        last
                    };
                    self.import(
                        pkg.to_string(),
                        Vec::new(),
                        vec![(last.to_string(), alias.to_string())],
                        line,
                    );
                } else if !path.is_empty() {
                    self.import(path, Vec::new(), Vec::new(), line);
                }
                Some(k)
            }
            "class" | "interface" | "object" => {
                let name = t.get(i + 1).and_then(T::id)?.to_string();
                let sub = if kw == "interface" {
                    "interface"
                } else {
                    "class"
                };
                let local = self.class(i + 1, &name, sub, line);
                self.colon_heritage(i + 2, &local, line);
                Some(i + 2)
            }
            "fun" => {
                let mut j = i + 1;
                if t.get(j).is_some_and(|x| x.is('<')) {
                    j = skip_group(t, j);
                }
                let first = t.get(j).and_then(T::id)?.to_string();
                // Extension function `fun Receiver.name(...)`
                let (name_idx, name, owner) = if t.get(j + 1).is_some_and(|x| x.is('.'))
                    && t.get(j + 2).and_then(T::id).is_some()
                {
                    let n = t[j + 2].id().unwrap().to_string();
                    (j + 2, n, Some((first, None)))
                } else {
                    (j, first, self.class_body().map(|c| (c, None)))
                };
                self.func(name_idx, &name, line, owner);
                Some(name_idx + 1)
            }
            _ => None,
        }
    }

    fn swift(&mut self, i: usize, kw: &str) -> Option<usize> {
        let t = self.t;
        let line = t[i].line;
        match kw {
            "import" if self.depth == 0 => {
                let (path, k) = dotted(t, i + 1, false);
                if !path.is_empty() {
                    self.import(path, Vec::new(), Vec::new(), line);
                }
                Some(k)
            }
            "class" | "struct" | "protocol" | "enum" | "actor" | "extension" => {
                let name = t.get(i + 1).and_then(T::id)?.to_string();
                if kw == "extension" {
                    self.pending = Some(Scope::Class(name));
                    return Some(i + 2);
                }
                let sub = match kw {
                    "protocol" => "interface",
                    "struct" => "struct",
                    "enum" => "enum",
                    _ => "class",
                };
                let local = self.class(i + 1, &name, sub, line);
                self.colon_heritage(i + 2, &local, line);
                Some(i + 2)
            }
            "func" => {
                let name = t.get(i + 1).and_then(T::id)?.to_string();
                let owner = self.class_body().map(|c| (c, None));
                self.func(i + 1, &name, line, owner);
                Some(i + 2)
            }
            _ => None,
        }
    }

    /// `extends A implements B, C` after a class name, up to its `{`.
    fn heritage(&mut self, mut j: usize, class: &str, line: u32) {
        let t = self.t;
        let mut rel = "";
        while j < t.len() && !t[j].is('{') && !t[j].is(';') {
            match t[j].id() {
                Some("extends") => rel = "EXTENDS",
                Some("implements") => rel = "IMPLEMENTS",
                Some(_) if !rel.is_empty() => {
                    let (name, k) = dotted(t, j, false);
                    self.p.inherits.push(Inherit {
                        class: class.to_string(),
                        parent: name.rsplit('.').next().unwrap_or(&name).to_string(),
                        rel,
                        line,
                    });
                    j = k;
                    if t.get(j).is_some_and(|x| x.is('<')) {
                        j = skip_group(t, j);
                    }
                    continue;
                }
                _ => {}
            }
            j += 1;
        }
    }

    /// A method declared directly in a class body: `name(...) [: T | throws X] {`.
    fn member(&mut self, i: usize) -> Option<usize> {
        let t = self.t;
        let class = self.class_body()?;
        let name = t[i].id()?;
        if CALL_KEYWORDS.contains(&name) && name != "constructor" {
            return None;
        }
        if i > 0 && t[i - 1].is('@') {
            // An annotation or decorator, not a member.
            return None;
        }
        if !t.get(i + 1).is_some_and(|x| x.is('(')) {
            // `name = (...) => {` class field holding a function.
            if matches!(self.lang, Lang::JavaScript | Lang::TypeScript)
                && t.get(i + 1).is_some_and(|x| x.is('='))
                && !t.get(i + 2).is_some_and(|x| x.is('='))
                && arrow_after(t, i + 2)
            {
                let name = name.to_string();
                self.func(i, &name, t[i].line, Some((class, None)));
                if !arrow_body_brace(t, i + 2) {
                    self.pending = None;
                }
                return Some(i + 2);
            }
            return None;
        }
        let end = skip_group(t, i + 1);
        let mut k = end;
        while k < t.len() && k < end + 24 {
            if t[k].is('{') {
                break;
            }
            if t[k].is(';') || t[k].is('=') || t[k].is('}') || t[k].is(',') {
                return None;
            }
            k += 1;
        }
        if !t.get(k).is_some_and(|x| x.is('{')) {
            return None;
        }
        let name = name.to_string();
        self.func(i, &name, t[i].line, Some((class, None)));
        Some(i + 1)
    }

    fn js(&mut self, i: usize, kw: &str) -> Option<usize> {
        let t = self.t;
        let line = t[i].line;
        match kw {
            "import" if t.get(i + 1).is_some_and(|x| !x.is('(') && !x.is('.')) => {
                let mut j = i + 1;
                let mut aliases = Vec::new();
                let mut names = Vec::new();
                while j < t.len() && j < i + 200 {
                    match &t[j].tok {
                        Tok::Str(s) => {
                            let s = s.clone();
                            self.import(s, aliases, names, line);
                            return Some(j + 1);
                        }
                        Tok::P('{') => {
                            let end = skip_group(t, j);
                            let mut k = j + 1;
                            while k < end {
                                if let Some(n) = t[k].id() {
                                    if n != "type" && n != "as" {
                                        let alias = if t.get(k + 1).is_some_and(|x| x.is_id("as")) {
                                            let a = t.get(k + 2).and_then(T::id).unwrap_or(n);
                                            k += 2;
                                            a
                                        } else {
                                            n
                                        };
                                        names.push((n.to_string(), alias.to_string()));
                                    }
                                }
                                k += 1;
                            }
                            j = end;
                            continue;
                        }
                        Tok::P('*') => {
                            if let Some(a) = t.get(j + 2).and_then(T::id) {
                                aliases.push(a.to_string());
                            }
                            j += 3;
                            continue;
                        }
                        Tok::Id(s) if s == "from" || s == "type" => {}
                        Tok::Id(s) => aliases.push(s.clone()),
                        Tok::P(';') => return Some(j),
                        _ => {}
                    }
                    j += 1;
                }
                Some(j)
            }
            "export" if t.get(i + 1).is_some_and(|x| x.is('*') || x.is('{')) => {
                // `export { a } from "m"` / `export * from "m"`
                let mut j = i + 1;
                while j < t.len() && j < i + 100 && !t[j].is(';') {
                    if t[j].is_id("from") {
                        if let Some(Tok::Str(s)) = t.get(j + 1).map(|x| &x.tok) {
                            let s = s.clone();
                            self.import(s, Vec::new(), Vec::new(), line);
                            return Some(j + 2);
                        }
                    }
                    if t[j].first && j > i + 1 {
                        break;
                    }
                    j += 1;
                }
                Some(i + 1)
            }
            "require" if t.get(i + 1).is_some_and(|x| x.is('(')) => {
                if let Some(Tok::Str(s)) = t.get(i + 2).map(|x| &x.tok) {
                    let s = s.clone();
                    let mut aliases = Vec::new();
                    let mut names = Vec::new();
                    if i >= 2 && t[i - 1].is('=') {
                        if let Some(a) = t[i - 2].id() {
                            aliases.push(a.to_string());
                        } else if t[i - 2].is('}') {
                            let mut k = i - 2;
                            while k > 0 && !t[k].is('{') {
                                if let Some(n) = t[k].id() {
                                    names.push((n.to_string(), n.to_string()));
                                }
                                k -= 1;
                            }
                        }
                    }
                    self.import(s, aliases, names, line);
                    return Some(i + 3);
                }
                None
            }
            "function" => {
                let mut j = i + 1;
                if t.get(j).is_some_and(|x| x.is('*')) {
                    j += 1;
                }
                let name = t.get(j).and_then(T::id)?.to_string();
                self.func(j, &name, line, None);
                Some(j + 1)
            }
            "class" | "interface" => {
                let name = t.get(i + 1).and_then(T::id)?.to_string();
                if name == "extends" || name == "implements" {
                    return None;
                }
                let sub = if kw == "interface" {
                    "interface"
                } else {
                    "class"
                };
                let local = self.class(i + 1, &name, sub, line);
                self.heritage(i + 2, &local, line);
                Some(i + 2)
            }
            "const" | "let" | "var" => {
                let name = t.get(i + 1).and_then(T::id)?.to_string();
                if !t.get(i + 2).is_some_and(|x| x.is('=') || x.is(':')) {
                    return None;
                }
                let mut j = i + 2;
                if t[j].is(':') {
                    // `const f: Handler = ...`
                    while j < t.len() && !t[j].is('=') && !t[j].is(';') && j < i + 30 {
                        j += 1;
                    }
                }
                if !t.get(j).is_some_and(|x| x.is('=')) || !arrow_after(t, j + 1) {
                    return None;
                }
                self.func(i + 1, &name, line, None);
                if !arrow_body_brace(t, j + 1) {
                    self.pending = None;
                }
                Some(j + 1)
            }
            _ => self.member(i),
        }
    }
}

/// True when the expression at `j` is a function: `function`, `async`, `(...) =>`, `x =>`.
fn arrow_after(t: &[T], mut j: usize) -> bool {
    if t.get(j).is_some_and(|x| x.is_id("async")) {
        j += 1;
    }
    match t.get(j) {
        Some(x) if x.is_id("function") => true,
        Some(x) if x.is('(') => {
            let mut k = skip_group(t, j);
            // optional return type annotation `): T =>`
            if t.get(k).is_some_and(|x| x.is(':')) {
                while k < t.len()
                    && k < j + 40
                    && !(t[k].is('=') && t.get(k + 1).is_some_and(|x| x.is('>')))
                {
                    k += 1;
                }
            }
            t.get(k).is_some_and(|x| x.is('=')) && t.get(k + 1).is_some_and(|x| x.is('>'))
        }
        Some(x) if x.id().is_some() => {
            t.get(j + 1).is_some_and(|x| x.is('=')) && t.get(j + 2).is_some_and(|x| x.is('>'))
        }
        _ => false,
    }
}

/// True when the function expression at `j` has a `{` body (not an expression body).
fn arrow_body_brace(t: &[T], j: usize) -> bool {
    let mut k = j;
    while k < t.len() && k < j + 80 {
        if t[k].is('=') && t.get(k + 1).is_some_and(|x| x.is('>')) {
            return t.get(k + 2).is_some_and(|x| x.is('{'));
        }
        if t[k].is_id("function") {
            return true;
        }
        if t[k].is(';') {
            return false;
        }
        k += 1;
    }
    false
}

// ---------------------------------------------------------------------------------------
// Graph
// ---------------------------------------------------------------------------------------

/// Module name of a file: dotted path for Python (`pkg/util.py` -> `pkg.util`), the
/// package for Go and Java, else the path without its extension.
fn module_name(file: Option<&str>, lang: Lang, package: Option<&str>) -> String {
    if let Some(p) = package.filter(|p| !p.is_empty()) {
        if matches!(lang, Lang::Go | Lang::Java | Lang::CSharp | Lang::Kotlin) {
            return p.to_string();
        }
    }
    let Some(f) = file.filter(|f| !f.is_empty()) else {
        return "module".to_string();
    };
    let f = f.replace('\\', "/");
    let stem = match f.rsplit_once('.') {
        Some((s, ext)) if !ext.contains('/') => s.to_string(),
        _ => f.clone(),
    };
    match lang {
        Lang::Python => stem.trim_start_matches("./").replace('/', "."),
        _ => stem,
    }
}

fn sep(lang: Lang) -> &'static str {
    if lang == Lang::Rust {
        "::"
    } else {
        "."
    }
}

/// Parses `src` and adds its facts to `g`. `line_of` maps a line of `src` to the locator
/// it cites (a notebook maps it to a cell and a line in that cell).
pub(crate) fn parse_into(
    g: &mut Graph,
    src: &str,
    lang: Lang,
    file: Option<&str>,
    locate: &dyn Fn(u32) -> Locator,
) {
    let started = std::time::Instant::now();
    let src = match src.char_indices().nth(MAX_SOURCE_CHARS) {
        Some((cut, _)) => {
            g.warn(format!(
                "source file is longer than {MAX_SOURCE_CHARS} chars; the rest was not read"
            ));
            &src[..cut]
        }
        None => src,
    };
    let toks = tokenize(src, lang);
    let parsed = match lang {
        Lang::Python => parse_python(&toks),
        _ => Brace {
            t: &toks,
            lang,
            p: Parsed::default(),
            stack: Vec::new(),
            depth: 0,
            pending: None,
            def_names: HashSet::new(),
        }
        .run(),
    };
    let lines: Vec<&str> = src.lines().collect();
    let quote = |l: u32| lines.get(l as usize - 1).map_or("", |s| s.trim());
    let module = module_name(file, lang, parsed.package.as_deref());
    let qual = |local: &str| format!("{module}{}{local}", sep(lang));
    let lang_name = lang.name();

    let first_line = lines.iter().position(|l| !l.trim().is_empty()).unwrap_or(0) as u32 + 1;
    let mkey = g.node(
        format!("module:{module}"),
        "Module",
        &module,
        &locate(first_line),
        quote(first_line),
    );
    g.prop(&mkey, "language", lang_name);
    if let Some(f) = file {
        g.prop(&mkey, "path", f);
    }

    // Imports, and the names they bind.
    let mut bound: HashMap<String, String> = HashMap::new();
    let mut python_imports = HashMap::<(&str, &str), Option<(u32, String)>>::new();
    for im in &parsed.imports {
        let at = locate(im.line);
        let k = g.node(
            format!("module:{}", im.target),
            "Module",
            &im.target,
            &at,
            quote(im.line),
        );
        if let Some(e) = g.edge("IMPORTS", &mkey, &k, &at, quote(im.line)) {
            if !im.names.is_empty() {
                let names: Vec<&str> = im.names.iter().map(|(n, _)| n.as_str()).collect();
                g.edge_prop(e, "names", names.join(", "));
            }
        }
        let s = if lang == Lang::Rust { "::" } else { "." };
        for (alias, full) in im.aliases.iter().map(|a| (a, im.target.clone())).chain(
            im.names
                .iter()
                .map(|(n, a)| (a, format!("{}{s}{n}", im.target))),
        ) {
            if lang != Lang::Python || im.scope.is_empty() {
                bound.insert(alias.clone(), full.clone());
            }
            if lang == Lang::Python {
                python_imports
                    .entry((&im.scope, alias))
                    .and_modify(|prev| {
                        if prev.as_ref().is_some_and(|(_, target)| target != &full) {
                            *prev = None;
                        }
                    })
                    .or_insert(Some((im.line, full)));
            }
        }
    }

    // Definitions.
    let mut keys: HashMap<String, String> = HashMap::new();
    let mut methods: HashMap<String, Vec<String>> = HashMap::new();
    for d in &parsed.defs {
        let at = locate(d.line);
        let name = qual(&d.local);
        let k = g.node(
            format!("{}:{name}", d.kind.to_ascii_lowercase()),
            d.kind,
            &name,
            &at,
            quote(d.line),
        );
        g.prop(&k, "language", lang_name);
        g.prop(&k, "kind", d.sub);
        keys.insert(format!("{}:{}", d.kind, d.local), k.clone());
        if d.kind == "Method" {
            let short = d.local.rsplit('.').next().unwrap_or(&d.local).to_string();
            methods.entry(short).or_default().push(d.local.clone());
        }
    }
    for d in &parsed.defs {
        let at = locate(d.line);
        let k = &keys[&format!("{}:{}", d.kind, d.local)];
        let (rel, owner) = match (&d.parent, d.kind) {
            (Some(c), "Method") => ("HAS_METHOD", keys.get(&format!("Class:{c}"))),
            (Some(f), _) => (
                "DEFINES",
                keys.get(&format!("Function:{f}"))
                    .or_else(|| keys.get(&format!("Method:{f}"))),
            ),
            (None, _) => ("DEFINES", Some(&mkey)),
        };
        let owner = owner.cloned().unwrap_or_else(|| mkey.clone());
        g.edge(rel, &owner, k, &at, quote(d.line));
        if d.kind == "Class" && d.local.contains('.') {
            // A nested class also belongs to its module.
            g.edge("DEFINES", &mkey, k, &at, quote(d.line));
        }
    }

    // Inheritance.
    for h in &parsed.inherits {
        let at = locate(h.line);
        let Some(ck) = keys.get(&format!("Class:{}", h.class)).cloned() else {
            continue;
        };
        let pk = match keys.get(&format!("Class:{}", h.parent)) {
            Some(k) => k.clone(),
            None => {
                let name = bound
                    .get(&h.parent)
                    .cloned()
                    .unwrap_or_else(|| h.parent.clone());
                let k = g.node(format!("class:{name}"), "Class", &name, &at, quote(h.line));
                g.prop(&k, "external", true);
                k
            }
        };
        g.edge(h.rel, &ck, &pk, &at, quote(h.line));
    }

    // Calls.
    let mut resolved = 0usize;
    let no_imports = HashMap::new();
    'calls: for c in &parsed.calls {
        let mut scoped_target = None;
        let receiver = c.qual.as_deref().unwrap_or(&c.name);
        let head = receiver.split('.').next().unwrap_or(receiver);
        for (depth, scope) in c.python_scopes.iter().enumerate() {
            if parsed
                .python_locals
                .get(scope)
                .is_some_and(|params| params.contains(head))
            {
                // The receiver is local. Existing local method resolution still applies.
                if c.qual.is_some() {
                    break;
                }
                continue 'calls;
            }
            let definition = if scope.is_empty() {
                head.to_owned()
            } else {
                format!("{scope}.{head}")
            };
            if let Some(key) = keys.get(&format!("Function:{definition}")) {
                if c.qual.is_some() {
                    continue 'calls;
                }
                scoped_target = Some(Target::Local(key.clone()));
                break;
            }
            if keys.contains_key(&format!("Class:{definition}")) {
                break;
            }
            if let Some(binding) = python_imports.get(&(scope, head)) {
                let Some((line, full)) = binding else {
                    continue 'calls;
                };
                if depth == 0 && *line > c.line {
                    continue 'calls;
                }
                let name = if c.qual.is_some() {
                    format!("{full}{}.{}", &receiver[head.len()..], c.name)
                } else {
                    full.clone()
                };
                scoped_target = Some(Target::External(name));
                break;
            }
        }
        let fallback = if lang == Lang::Python {
            &no_imports
        } else {
            &bound
        };
        let Some(target) =
            scoped_target.or_else(|| resolve_call(c, &keys, &methods, fallback, lang))
        else {
            continue;
        };
        let at = locate(c.line);
        let to = match target {
            Target::Local(k) => k,
            Target::External(name) => {
                let k = g.node(
                    format!("function:{name}"),
                    "Function",
                    &name,
                    &at,
                    quote(c.line),
                );
                g.prop(&k, "external", true);
                k
            }
        };
        let from = c
            .from
            .as_ref()
            .and_then(|f| {
                keys.get(&format!("Function:{f}"))
                    .or_else(|| keys.get(&format!("Method:{f}")))
            })
            .cloned()
            .unwrap_or_else(|| mkey.clone());
        if g.edge("CALLS", &from, &to, &at, quote(c.line)).is_some() {
            resolved += 1;
        }
    }
    debug!(
        language = lang_name,
        module = %module,
        call_sites = parsed.calls.len(),
        resolved,
        "calls resolved"
    );
    info!(
        language = lang_name,
        module = %module,
        definitions = parsed.defs.len(),
        imports = parsed.imports.len(),
        calls = resolved,
        elapsed_ms = started.elapsed().as_millis() as u64,
        "source code parsed"
    );
}

enum Target {
    Local(String),
    External(String),
}

fn resolve_call(
    c: &Call,
    keys: &HashMap<String, String>,
    methods: &HashMap<String, Vec<String>>,
    bound: &HashMap<String, String>,
    lang: Lang,
) -> Option<Target> {
    let local = |kind: &str, l: &str| keys.get(&format!("{kind}:{l}")).cloned().map(Target::Local);
    let s = if lang == Lang::Rust { "::" } else { "." };
    match c.qual.as_deref() {
        None => {
            // A nested function of the caller, a top-level function, a method of the same
            // class (Java and Go call them unqualified), then an imported name.
            if let Some(f) = &c.from {
                if let Some(t) = local("Function", &format!("{f}.{}", c.name)) {
                    return Some(t);
                }
            }
            if let Some(t) = local("Function", &c.name) {
                return Some(t);
            }
            if let Some(cl) = &c.class {
                if matches!(
                    lang,
                    Lang::Java
                        | Lang::Go
                        | Lang::JavaScript
                        | Lang::TypeScript
                        | Lang::CSharp
                        | Lang::Kotlin
                        | Lang::Swift
                        | Lang::C
                        | Lang::Cpp
                ) {
                    if let Some(t) = local("Method", &format!("{cl}.{}", c.name)) {
                        return Some(t);
                    }
                }
            }
            if local("Class", &c.name).is_some() {
                return None;
            }
            bound
                .get(&c.name)
                .map(|full| Target::External(full.clone()))
        }
        Some(q) => {
            let head = q.split('.').next().unwrap_or(q);
            let own =
                matches!(head, "self" | "this" | "Self" | "cls") || c.recv.as_deref() == Some(head);
            if own && q == head {
                if let Some(cl) = &c.class {
                    return local("Method", &format!("{cl}.{}", c.name));
                }
            }
            if let Some(t) = local("Method", &format!("{q}.{}", c.name)) {
                return Some(t);
            }
            if let Some(full) = bound.get(head) {
                let rest = q.strip_prefix(head).unwrap_or("").replace('.', s);
                return Some(Target::External(format!("{full}{rest}{s}{}", c.name)));
            }
            if head == "?" || head == "super" {
                return None;
            }
            // `obj.method()` where exactly one class here defines `method`.
            match methods.get(&c.name).map(Vec::as_slice) {
                Some([only]) => local("Method", only),
                _ => None,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn graph(src: &str, lang: Lang, file: &str) -> Graph {
        let mut g = Graph::default();
        parse_into(&mut g, src, lang, Some(file), &|l| Locator {
            line: Some(l),
            ..Locator::default()
        });
        g
    }

    fn has_edge(g: &Graph, kind: &str, from: &str, to: &str) -> bool {
        let name = |k: &str| g.get(k).map(|n| n.name.clone()).unwrap_or_default();
        g.edges
            .iter()
            .any(|e| e.kind == kind && name(&e.from) == from && name(&e.to) == to)
    }

    fn names(g: &Graph) -> BTreeMap<String, String> {
        g.nodes
            .iter()
            .map(|n| (n.name.clone(), n.kind.clone()))
            .collect()
    }

    #[test]
    fn python_defs_calls_imports() {
        let src = "import os\nfrom pkg.util import helper as h\n\n\
                   class Greeter(Base):\n    \"\"\"Says hi.\n    def fake(): pass\n    \"\"\"\n    def greet(self, who):\n        msg = h(who)  # call\n        return self.shout(msg)\n\n    def shout(self, s):\n        return os.path.join(s)\n\n\
                   def main():\n    g = Greeter()\n    g.greet('x')\n";
        let g = graph(src, Lang::Python, "app/main.py");
        let n = names(&g);
        assert_eq!(n["app.main"], "Module");
        assert_eq!(n["app.main.Greeter"], "Class");
        assert_eq!(n["app.main.Greeter.greet"], "Method");
        assert_eq!(n["app.main.main"], "Function");
        assert!(!n.contains_key("app.main.fake"), "{n:?}");
        assert!(has_edge(&g, "IMPORTS", "app.main", "os"));
        assert!(has_edge(&g, "IMPORTS", "app.main", "pkg.util"));
        assert!(has_edge(
            &g,
            "HAS_METHOD",
            "app.main.Greeter",
            "app.main.Greeter.greet"
        ));
        assert!(has_edge(
            &g,
            "CALLS",
            "app.main.Greeter.greet",
            "app.main.Greeter.shout"
        ));
        assert!(has_edge(
            &g,
            "CALLS",
            "app.main.Greeter.greet",
            "pkg.util.helper"
        ));
        assert!(has_edge(
            &g,
            "CALLS",
            "app.main.Greeter.shout",
            "os.path.join"
        ));
        assert!(has_edge(
            &g,
            "CALLS",
            "app.main.main",
            "app.main.Greeter.greet"
        ));
        assert!(has_edge(&g, "EXTENDS", "app.main.Greeter", "Base"));
        let greet = g
            .nodes
            .iter()
            .find(|n| n.name == "app.main.Greeter.greet")
            .unwrap();
        assert_eq!(greet.cites[0].at.line, Some(8));
        assert_eq!(greet.cites[0].quote, "def greet(self, who):");
    }

    #[test]
    fn typescript_and_javascript() {
        let src = "import { readFile as rf } from 'fs';\nimport * as path from \"path\";\nconst lodash = require('lodash');\n\n\
                   export class Store extends Base implements Repo {\n  load(id: string): Item {\n    return this.parse(rf(id));\n  }\n  parse = (s) => {\n    return lodash.trim(s);\n  }\n}\n\n\
                   export function run() {\n  const s = new Store();\n  helper(path.join('a'));\n}\nconst helper = async (x) => { return x; };\n";
        let g = graph(src, Lang::TypeScript, "src/store.ts");
        assert!(has_edge(&g, "IMPORTS", "src/store", "fs"));
        assert!(has_edge(&g, "IMPORTS", "src/store", "lodash"));
        assert!(has_edge(
            &g,
            "HAS_METHOD",
            "src/store.Store",
            "src/store.Store.load"
        ));
        assert!(has_edge(
            &g,
            "CALLS",
            "src/store.Store.load",
            "src/store.Store.parse"
        ));
        assert!(has_edge(&g, "CALLS", "src/store.Store.load", "fs.readFile"));
        assert!(has_edge(
            &g,
            "CALLS",
            "src/store.Store.parse",
            "lodash.trim"
        ));
        assert!(has_edge(&g, "CALLS", "src/store.run", "src/store.helper"));
        assert!(has_edge(&g, "CALLS", "src/store.run", "path.join"));
        assert!(has_edge(&g, "EXTENDS", "src/store.Store", "Base"));
        assert!(has_edge(&g, "IMPLEMENTS", "src/store.Store", "Repo"));
    }

    #[test]
    fn rust_go_java() {
        let rs = "use std::collections::HashMap;\nuse crate::db::{open, Conn as C};\n\npub struct Cache { m: HashMap<String, u32> }\n\n\
                  impl Cache {\n    pub fn new() -> Self { Self { m: HashMap::new() } }\n    fn get(&self, k: &str) -> Option<&u32> { let c = open(); self.m.get(k) }\n}\n\n\
                  impl Drop for Cache { fn drop(&mut self) { println!(\"bye {}\", 'x'); } }\n\nfn main<'a>() { let c = Cache::new(); c.get(\"k\"); }\n";
        let g = graph(rs, Lang::Rust, "src/cache.rs");
        assert!(has_edge(&g, "IMPORTS", "src/cache", "std::collections"));
        assert!(has_edge(&g, "IMPORTS", "src/cache", "crate::db"));
        assert!(has_edge(
            &g,
            "HAS_METHOD",
            "src/cache::Cache",
            "src/cache::Cache.get"
        ));
        assert!(has_edge(
            &g,
            "CALLS",
            "src/cache::Cache.get",
            "crate::db::open"
        ));
        assert!(has_edge(
            &g,
            "CALLS",
            "src/cache::main",
            "src/cache::Cache.new"
        ));
        assert!(has_edge(
            &g,
            "CALLS",
            "src/cache::main",
            "src/cache::Cache.get"
        ));
        assert!(has_edge(&g, "IMPLEMENTS", "src/cache::Cache", "Drop"));

        let go = "package store\n\nimport (\n\t\"fmt\"\n\tlog \"github.com/x/logger\"\n)\n\ntype Store struct {\n\tn int\n}\n\n\
                  func (s *Store) Save(k string) error {\n\tfmt.Println(k)\n\treturn s.flush()\n}\n\nfunc (s *Store) flush() error { log.Info(`done`); return nil }\n\nfunc New() *Store { return &Store{} }\n";
        let g = graph(go, Lang::Go, "store/store.go");
        assert!(has_edge(&g, "IMPORTS", "store", "fmt"));
        assert!(has_edge(
            &g,
            "HAS_METHOD",
            "store.Store",
            "store.Store.Save"
        ));
        assert!(has_edge(&g, "CALLS", "store.Store.Save", "fmt.Println"));
        assert!(has_edge(
            &g,
            "CALLS",
            "store.Store.Save",
            "store.Store.flush"
        ));
        assert!(has_edge(
            &g,
            "CALLS",
            "store.Store.flush",
            "github.com/x/logger.Info"
        ));
        assert!(has_edge(&g, "DEFINES", "store", "store.New"));

        let java = "package com.acme;\n\nimport java.util.List;\n\npublic class Billing extends Service implements Api {\n  private int n = compute();\n  public Billing() { super(); }\n  @Override\n  public List<String> run(int x) throws Exception {\n    validate(x);\n    return List.of(\"a\");\n  }\n  private void validate(int x) { if (x < 0) { throw new IllegalArgumentException(); } }\n}\n";
        let g = graph(java, Lang::Java, "Billing.java");
        assert!(has_edge(&g, "IMPORTS", "com.acme", "java.util"));
        assert!(has_edge(
            &g,
            "HAS_METHOD",
            "com.acme.Billing",
            "com.acme.Billing.run"
        ));
        assert!(has_edge(
            &g,
            "CALLS",
            "com.acme.Billing.run",
            "com.acme.Billing.validate"
        ));
        assert!(has_edge(
            &g,
            "CALLS",
            "com.acme.Billing.run",
            "java.util.List.of"
        ));
        assert!(has_edge(&g, "EXTENDS", "com.acme.Billing", "Service"));
        let n = names(&g);
        assert!(!n.contains_key("com.acme.Billing.compute"), "{n:?}");
        assert!(!n.contains_key("com.acme.Billing.if"), "{n:?}");
    }

    /// A class whose declaration ends without `{` or `;` takes no parent from the
    /// next declaration (mission 120 counterexample: Kotlin primary constructors).
    #[test]
    fn colon_heritage_stays_inside_its_declaration() {
        let parents = |g: &Graph| -> Vec<String> {
            let name = |k: &str| g.get(k).map(|n| n.name.clone()).unwrap_or_default();
            let mut v: Vec<String> = g
                .edges
                .iter()
                .filter(|e| e.kind == "EXTENDS")
                .map(|e| format!("{} -> {}", name(&e.from), name(&e.to)))
                .collect();
            v.sort();
            v
        };
        let kt = "package a\n\nclass User(val name: String)\nclass Repo : Base()\ndata class Row(val id: Int)\n\n@Serializable\nclass Doc : Base(), Api\n";
        let g = graph(kt, Lang::Kotlin, "a.kt");
        assert_eq!(
            parents(&g),
            ["a.Doc -> Api", "a.Doc -> Base", "a.Repo -> Base"]
        );

        let swift =
            "struct Point\nclass Repo: Base {\n}\nfinal class View\nclass Cell: UIView {}\n";
        let g = graph(swift, Lang::Swift, "a.swift");
        let p = parents(&g);
        assert!(
            p.iter()
                .all(|e| !e.contains("Point") && !e.contains("View ->")),
            "{p:?}"
        );
        assert!(p.iter().any(|e| e.ends_with("Repo -> Base")), "{p:?}");

        let cs = "namespace App {\n  public record User(string Name)\n  public class Repo : Base { }\n}\n";
        let g = graph(cs, Lang::CSharp, "a.cs");
        let p = parents(&g);
        assert!(p.iter().all(|e| !e.contains("User")), "{p:?}");
        assert!(p.iter().any(|e| e.ends_with("Repo -> Base")), "{p:?}");
    }

    #[test]
    fn kotlin_swift_csharp_colon_heritage_boundaries() {
        let kt = "data class User(val name: String)\n\
                  class Child : Base()\n\
                  class Repo(val id: Int) : Store(id), Closable {\n\
                      fun load() {}\n\
                  }\n";
        let g = graph(kt, Lang::Kotlin, "a.kt");
        assert!(!has_edge(&g, "EXTENDS", "a.User", "Base"));
        assert!(!has_edge(&g, "EXTENDS", "a.User", "Store"));
        assert!(has_edge(&g, "EXTENDS", "a.Child", "Base"));
        assert!(!has_edge(&g, "EXTENDS", "a.Child", "Store"));
        assert!(has_edge(&g, "EXTENDS", "a.Repo", "Store"));
        assert!(has_edge(&g, "EXTENDS", "a.Repo", "Closable"));

        let sw = "struct Point { let x: Int }\n\
                  class Store<T>: Base, Codable where T: Hashable {\n\
                      func save() {}\n\
                  }\n";
        let g = graph(sw, Lang::Swift, "a.swift");
        assert!(!has_edge(&g, "EXTENDS", "a.Point", "Base"));
        assert!(has_edge(&g, "EXTENDS", "a.Store", "Base"));
        assert!(has_edge(&g, "EXTENDS", "a.Store", "Codable"));
        assert!(!has_edge(&g, "EXTENDS", "a.Store", "Hashable"));

        let cs = "public record User(string Name);\n\
                  public class Repo(int id) : Base, IRepo {\n\
                      public void Run() {}\n\
                  }\n";
        let g = graph(cs, Lang::CSharp, "a.cs");
        assert!(!has_edge(&g, "EXTENDS", "a.User", "Base"));
        assert!(has_edge(&g, "EXTENDS", "a.Repo", "Base"));
        assert!(has_edge(&g, "EXTENDS", "a.Repo", "IRepo"));
    }
}
