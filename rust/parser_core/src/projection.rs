use super::*;
use ir::GraphicState;
use std::sync::Arc;

pub(super) const MAX_FONT_ALIAS_BYTES: usize = 4096;

impl ScopeFonts {
    fn find_entry(&mut self, name: &str) -> (Option<usize>, bool) {
        if let Some(resolved) = self.resolved.get(name) {
            return (*resolved, false);
        }
        if let Some(index) = self.exact.get(name).copied() {
            self.resolved.insert(name.to_owned(), Some(index));
            return (Some(index), false);
        }
        let mut skipped_overlong = name.len() > MAX_FONT_ALIAS_BYTES;
        let resolved = if skipped_overlong {
            None
        } else {
            self.entries.iter().position(|font| {
                if font.name.len() > MAX_FONT_ALIAS_BYTES {
                    skipped_overlong = true;
                    return false;
                }
                let mut alias = font.name.trim_start_matches('/').to_owned();
                loop {
                    let next = tokens::decode_name(&alias);
                    if next == alias {
                        return false;
                    }
                    if next == name {
                        return true;
                    }
                    alias = next;
                }
            })
        };
        self.resolved.insert(name.to_owned(), resolved);
        (resolved, skipped_overlong)
    }
}
pub(super) enum Buffered {
    // Projection filters these chars, but they still count toward a native batch.
    FilteredChar,
    Char {
        bbox: [f64; 4],
        size: f64,
        advance: f64,
        cid: u32,
        decode: Option<String>,
        inferred_equal: bool,
        font: Option<String>,
        font_descent: f64,
        font_xref: i64,
        vertical: bool,
        xid: i64,
        order: i64,
        snap: Snapshot,
        render_mode: ir::SourceRenderMode,
        visibility: ir::SourceVisibilitySignals,
        tm: Matrix,
        horizontal_aspect: Option<f64>,
    },
    Curve {
        path: Vec<ir::PathOp>,
        primitive: Option<Vec<f64>>,
        ctm: Matrix,
        xid: i64,
        order: i64,
        snap: Snapshot,
        clip_id: Option<ir::ClipId>,
        stroke: bool,
        fill: bool,
        evenodd: bool,
    },
    Shading {
        name: String,
        ctm: Matrix,
        xid: i64,
        order: i64,
        snap: Snapshot,
        clip_id: Option<ir::ClipId>,
    },
}
// The reference stores font xrefs and Form ids in the same dictionary. A Form
// can therefore overwrite a glyph entry in a cached font map, including making
// cycles. Integer arena links retain that aliasing without leaking Rc cycles.
#[derive(Clone, Copy)]
enum BboxValue {
    Box([f64; 4]),
    Map(usize),
}
#[derive(Default)]
pub(super) struct BboxMap {
    // Initial glyph entries are immutable in the backend. Only dictionary
    // overwrites and appended keys need storage in this aliased map.
    base: Option<Arc<fonts::FontBackend>>,
    values: HashMap<Option<i64>, BboxValue>,
    order: Vec<Option<i64>>,
}
impl BboxMap {
    fn base_len(&self) -> usize {
        self.base.as_ref().map_or(0, |b| b.projection_bboxes.len())
    }
    fn base_index(&self, key: Option<i64>) -> Option<usize> {
        usize::try_from(key?).ok().filter(|&i| i < self.base_len())
    }
    fn get(&self, key: Option<i64>) -> Option<BboxValue> {
        self.values.get(&key).copied().or_else(|| {
            let i = self.base_index(key)?;
            Some(BboxValue::Box(self.base.as_ref()?.projection_bboxes[i]))
        })
    }
    fn len(&self) -> usize {
        self.base_len() + self.order.len()
    }
    fn key(&self, index: usize) -> Option<i64> {
        let base_len = self.base_len();
        if index < base_len {
            Some(index as i64)
        } else {
            self.order[index - base_len]
        }
    }
    #[cfg(feature = "memory-profile")]
    pub(super) fn memory_profile(&self) -> serde_json::Value {
        serde_json::json!({"entries":self.len(), "base_entries":self.base_len(), "overrides":self.values.len(), "capacity":self.values.capacity(), "order_capacity":self.order.capacity()})
    }
    fn insert(&mut self, key: Option<i64>, value: BboxValue) {
        let in_base = self.base_index(key).is_some();
        if self.values.insert(key, value).is_none() && !in_base {
            self.order.push(key);
        }
    }
}

impl Parser {
    fn curve_ctm(&mut self, matrix: Matrix) -> ir::CtmId {
        *self
            .curve_ctms
            .entry(matrix.map(f64::to_bits))
            .or_insert_with(|| self.curve_ctm_pool.push(matrix))
    }

    pub(super) fn prepare_form_resources(&mut self, resources: &Arc<Object>) {
        let graph_key = self
            .inherited_objects
            .object_ids
            .get(&(Arc::as_ptr(resources) as usize))
            .copied();
        if let Some(graph_key) = graph_key {
            if let Some(prepared) = self.prepared_resource_graphs.get(&graph_key) {
                self.prepared_form_resources = Arc::clone(prepared);
                return;
            }
        }
        // PreparedXObject is cached by xref in a depth-first walk of the entire
        // page resource graph. A missing Resources therefore retains the first
        // fallback, even when the same Form is later used under another parent.
        let root_resources = Arc::clone(resources);
        let mut prepared = HashMap::new();
        let mut resource_objects = HashMap::new();
        let mut stack = vec![(None, Arc::clone(&root_resources))];
        let mut expanded_resources = HashSet::new();
        while let Some((form, resources)) = stack.pop() {
            if let Some(id) = form {
                if prepared.contains_key(&id) {
                    continue;
                }
                prepared.insert(id, Arc::clone(&resources));
            }
            let Ok(d) = dict(&self.pdf, &resources) else {
                continue;
            };
            // Like resource_map_cache in the reference, expand each resolved
            // resource dictionary once. Register every Form's first fallback
            // above even when its resource graph was already expanded.
            // The root Arc and prepared map keep direct dictionaries alive.
            if !expanded_resources.insert(d as *const Dictionary as usize) {
                continue;
            }
            let children = d.get(b"XObject").ok().and_then(|o| dict(&self.pdf, o).ok());
            let Some(children) = children else { continue };
            // Push one resource graph at a time in PDF dictionary order.
            let mut pending = Vec::new();
            for (_, object) in children.iter() {
                let Object::Reference(id) = object else {
                    continue;
                };
                if prepared.contains_key(id) {
                    continue;
                }
                let Ok(child) = dict(&self.pdf, object) else {
                    continue;
                };
                if child.get(b"Subtype").ok().and_then(|o| o.as_name().ok()) != Some(b"Form") {
                    continue;
                }
                let next = child
                    .get(b"Resources")
                    .ok()
                    .filter(|o| object_truthy(o))
                    .map(|direct| {
                        let key = direct as *const Object as usize;
                        resource_objects
                            .entry(key)
                            .or_insert_with(|| Arc::new(direct.clone()))
                            .clone()
                    })
                    .unwrap_or_else(|| Arc::clone(&resources));
                pending.push((*id, next));
            }
            // Defer insertion until a child is visited, not when queued: earlier
            // siblings' descendants must win over later siblings.
            for (id, next) in pending.into_iter().rev() {
                stack.push((Some(id), next));
            }
        }
        let prepared = Arc::new(prepared);
        self.prepared_form_resources = Arc::clone(&prepared);
        if let Some(graph_key) = graph_key {
            self.prepared_resource_graphs
                .insert(graph_key, Arc::clone(&prepared));
        }
    }
    pub(super) fn fonts(&mut self, resources: &Object) -> Result<ScopeFonts> {
        if let Some(fonts) = self.scope_font_cache.get(&self.scope_path) {
            return Ok(fonts.clone());
        }
        if self.scope_path.is_empty() {
            let fonts = self.resolve_scope_fonts(resources)?;
            self.scope_font_cache.insert(Vec::new(), fonts.clone());
            return Ok(fonts);
        }
        // PageResourceBundle.get_direct_font_map re-resolves the ancestors on
        // a cache miss, overwriting intermediate direct maps along that path.
        // A repeated cached path retains its direct backend identities.
        let path = self.scope_path.clone();
        let mut current_resources = self.root_resources.clone();
        let mut current = self.resolve_scope_fonts(&current_resources)?;
        self.scope_font_cache
            .entry(Vec::new())
            .or_insert_with(|| current.clone());
        let mut prefix = Vec::new();
        for name in path {
            let object = dict(&self.pdf, &current_resources)
                .ok()
                .and_then(|d| d.get(b"XObject").ok())
                .and_then(|o| dict(&self.pdf, o).ok())
                .and_then(|d| d.get(name.as_bytes()).ok());
            let cached = object
                .and_then(|o| o.as_reference().ok())
                .and_then(|id| self.prepared_form_resources.get(&id));
            let next = cached
                .cloned()
                .or_else(|| {
                    object
                        .and_then(|o| dict(&self.pdf, o).ok())
                        .and_then(|d| d.get(b"Resources").ok())
                        .filter(|o| object_truthy(o))
                        .map(|resources| Arc::new(resources.clone()))
                })
                .unwrap_or_else(|| current_resources.clone());
            current = self.resolve_scope_fonts(&next)?;
            prefix.push(name);
            self.scope_font_cache
                .insert(prefix.clone(), current.clone());
            current_resources = next;
        }
        Ok(current)
    }
    fn resolve_scope_fonts(&mut self, resources: &Object) -> Result<ScopeFonts> {
        let mut entries = Vec::new();
        let specs = dict(&self.pdf, resources)
            .ok()
            .and_then(|d| d.get(b"Font").ok())
            .and_then(|o| dict(&self.pdf, o).ok());
        if let Some(specs) = specs {
            for (name, obj) in specs.iter() {
                // Prepared resource construction ignores non-dictionary fonts.
                if !matches!(resolve(&self.pdf, obj), Ok(Object::Dictionary(_))) {
                    continue;
                }
                let id = if let Object::Reference(id) = obj {
                    Some(*id)
                } else {
                    None
                };
                let was_cached = id.is_some_and(|i| self.font_cache.contains_key(&i));
                let backend = if let Some(c) = id.and_then(|i| self.font_cache.get(&i)) {
                    Arc::clone(c)
                } else {
                    let f = fonts::FontBackend::from_object_with_cache(
                        &self.pdf,
                        obj,
                        &mut self.font_resources,
                    )
                    .map_err(|e| {
                        if let fonts::FontError::Resource(mut resource) = e {
                            if let Some(id) = id {
                                resource.object_ref.get_or_insert(id);
                            }
                            return Error::from(resource);
                        }
                        Error::new(
                            e.kind(),
                            format!(
                                "font {:?} xref {:?}: {e}",
                                String::from_utf8_lossy(name),
                                id
                            ),
                        )
                    })?;
                    let f = Arc::new(f);
                    if let Some(id) = id {
                        self.font_cache.insert(id, Arc::clone(&f));
                    }
                    f
                };
                let font_name = String::from_utf8_lossy(name).to_string();
                let xref = id.map(|x| x.0 as i64).unwrap_or(0);
                let identity = if id.is_some() {
                    xref
                } else {
                    self.next_direct_font -= 1;
                    self.next_direct_font
                };
                let legacy_descent = *self
                    .legacy_cache
                    .entry((identity, font_name.clone()))
                    .or_insert(if was_cached {
                        0.
                    } else {
                        backend.legacy_descent
                    });
                entries.push(FontEntry {
                    name: font_name,
                    xref,
                    identity,
                    backend,
                    legacy_descent,
                });
            }
        }
        let mut exact = HashMap::new();
        for (index, font) in entries.iter().enumerate() {
            exact.entry(font.name.clone()).or_insert(index);
        }
        Ok(ScopeFonts {
            entries,
            exact,
            resolved: HashMap::new(),
        })
    }
    fn record_bbox_map(&mut self, f: &FontEntry, descent: f64, form: Option<i64>) {
        let key = (f.identity, f.name.clone(), descent.to_bits());
        let map = if let Some(&map) = self.bbox_map_cache.get(&key) {
            map
        } else {
            let values = BboxMap {
                base: (f.xref != 0).then(|| Arc::clone(&f.backend)),
                ..BboxMap::default()
            };
            let map = self.bbox_maps.len();
            self.bbox_maps.push(values);
            self.bbox_map_cache.insert(key, map);
            map
        };
        if let Some(xid) = form {
            let scope = if let Some(&scope) = self.page_bbox_maps.get(&Some(xid)) {
                scope
            } else {
                let scope = self.bbox_maps.len();
                self.bbox_maps.push(BboxMap::default());
                self.page_bbox_maps.insert(Some(xid), scope);
                scope
            };
            self.bbox_maps[scope].insert((f.xref != 0).then_some(f.xref), BboxValue::Map(map));
        } else {
            self.page_bbox_maps
                .insert((f.xref != 0).then_some(f.xref), map);
        }
    }
    fn character_bbox(&self, xid: i64, xref: i64, cid: u32) -> Result<Option<[f64; 4]>> {
        let xref = (xref != 0).then_some(xref);
        let map = if let Some(&scope) = self.page_bbox_maps.get(&Some(xid)) {
            match self.bbox_maps[scope].get(xref) {
                Some(BboxValue::Map(map)) => map,
                _ => return Ok(None),
            }
        } else {
            let Some(&map) = self.page_bbox_maps.get(&xref) else {
                return Ok(None);
            };
            map
        };
        match self.bbox_maps[map].get(Some(i64::from(cid))) {
            Some(BboxValue::Box(bbox)) => Ok(Some(bbox)),
            Some(BboxValue::Map(map)) => {
                // Python unpacks dictionary keys when this accidental value has
                // length four; otherwise its len(...) == 4 test rejects it.
                let keys = &self.bbox_maps[map];
                if keys.len() != 4 {
                    return Ok(None);
                }
                let mut bbox = [0.; 4];
                for (i, coord) in bbox.iter_mut().enumerate() {
                    *coord = keys.key(i).ok_or_else(|| {
                        Error::new("TypeError", "unsupported operand type for None font xref")
                    })? as f64;
                }
                Ok(Some(bbox))
            }
            None => Ok(None),
        }
    }
    pub(super) fn install_fonts(
        &mut self,
        fs: &ScopeFonts,
        slot: Option<usize>,
        _legacy: bool,
    ) -> Result<()> {
        for f in &fs.entries {
            let b = &f.backend;
            let descent = if self.emitted_fonts.insert((f.identity, f.name.clone())) {
                f.legacy_descent
            } else {
                0.
            };
            let xid = slot.map(|i| self.xobjects[i].xobj_id().0 as i64).unwrap_or(0);
            self.projected_descents.insert(
                (xid, f.name.clone()),
                b.type3_metrics
                    .as_ref()
                    .filter(|_| f.xref != 0)
                    .map(|m| m.descent)
                    .unwrap_or(descent),
            );
            self.record_bbox_map(f, descent, slot.map(|_| xid));
            let font_id = ir::FontId(self.doc_fonts.len());
            let font = ir::FontResource {
                id: font_id,
                source_key: tokens::canonical_name(&f.name),
                name: b.font_name.clone(),
                encoding_length: b.encoding_length as i64,
                font_subtype: (f.xref != 0).then(|| b.font_subtype.clone()),
                inferred_equals: (!b.inferred_equals.is_empty()).then(|| b.inferred_equals.clone()),
                type3_em_height: b
                    .type3_metrics
                    .as_ref()
                    .filter(|_| f.xref != 0)
                    .map(|m| m.em_height),
                style_flags: ir::FontStyleFlags {
                    bold: b.style.map(|style| style.bold),
                    italic: b.style.map(|style| style.italic),
                    monospace: b.style.map(|style| style.mono),
                    serif: b.style.map(|style| style.serif),
                },
                xref_id: (f.xref != 0).then_some(f.xref),
            };
            let id = self.doc_fonts.push(font);
            debug_assert_eq!(id, font_id);
            if let Some((_, value)) = self
                .available_fonts
                .iter_mut()
                .find(|(name, _)| name == &f.name)
            {
                *value = id;
            } else {
                self.available_fonts.push((f.name.clone(), id));
            }
            let fonts = if let Some(slot) = slot {
                self.xobjects[slot].fonts_mut()
            } else {
                &mut self.page_fonts
            }; // Resource keys are unique; inherited fonts are replaced by same id.
               // Keep source order; Python removes the prior font before appending.
               // The inherited font names are tracked by the enclosing scope.
            let names = &mut self.font_names[slot.map(|x| x + 1).unwrap_or(0)];
            if let Some(i) = names.iter().position(|n| n == &f.name) {
                names.remove(i);
                fonts.remove(i);
            }
            names.push(f.name.clone());
            fonts.push(id);
        }
        Ok(())
    }
    pub(super) fn inherited_font_edges(
        &self,
        _fonts: &ScopeFonts,
        _slot: Option<usize>,
    ) -> Vec<ir::FontId> {
        self.available_fonts.iter().map(|(_, id)| *id).collect()
    }
    pub(super) fn ensure_text_font(&mut self, st: &State, fonts: &mut ScopeFonts) -> Result<()> {
        let Some(name) = st.font.as_ref() else {
            return Ok(());
        };
        if self.find_font(st, fonts).is_some() {
            return Ok(());
        }
        // PageResourceBundle.get_font creates this backend only when an absent
        // font is actually used, without registering a resource font in the IL.
        let mut spec = lopdf::Dictionary::new();
        spec.set("Subtype", Object::Name(b"Type1".to_vec()));
        spec.set("BaseFont", Object::Name(name.as_bytes().to_vec()));
        let backend = Arc::new(fonts::FontBackend::from_object_with_cache(
            &self.pdf,
            &Object::Dictionary(spec),
            &mut self.font_resources,
        )?);
        self.next_direct_font -= 1;
        self.fallback_fonts.insert(
            name.clone(),
            FontEntry {
                name: "UNKNOW".into(),
                xref: 0,
                identity: self.next_direct_font,
                legacy_descent: backend.legacy_descent,
                backend,
            },
        );
        Ok(())
    }
    fn find_font<'a>(
        &'a mut self,
        st: &State,
        fonts: &'a mut ScopeFonts,
    ) -> Option<&'a FontEntry> {
        let name = st.font.as_ref()?;
        let (resolved, skipped_overlong) = fonts.find_entry(name);
        if skipped_overlong {
            self.diagnostics.long_font_alias_skips += 1;
        }
        resolved
            .and_then(|index| fonts.entries.get(index))
            .or_else(|| self.fallback_fonts.get(name))
    }
    pub(super) fn advance(
        &mut self,
        st: &mut State,
        seq: &[Token],
        fonts: &mut ScopeFonts,
    ) -> Result<()> {
        if let Some(f) = self.find_font(st, fonts).cloned() {
            let b = &f.backend;
            let scale = st.tz * 0.01;
            let cs = st.tc * scale;
            let ws = if b.multibyte { 0. } else { st.tw * scale };
            let dx = 0.001 * st.size * scale;
            let mut need = false;
            for t in seq {
                match t {
                    Token::Int(_) | Token::Real(_) => {
                        if b.vertical {
                            st.line[1] -= t.number()? * dx
                        } else {
                            st.line[0] -= t.number()? * dx
                        }
                        need = true
                    }
                    Token::Str(bytes, _) => {
                        for cid in b.decode(bytes) {
                            let i = if b.vertical { 1 } else { 0 };
                            if need {
                                st.line[i] += cs
                            }
                            st.line[i] += b
                                .width_with_policy(cid, self.pdf.parser_policy.as_ref())?
                                * st.size
                                * scale;
                            if cid == 32 && ws != 0. {
                                st.line[i] += ws
                            }
                            need = true
                        }
                    }
                    _ => {
                        return Err(Error::new(
                            "ValueError",
                            "Expected string or numeric text segment",
                        ));
                    }
                }
            }
        }
        Ok(())
    }
    pub(super) fn text(
        &mut self,
        st: &State,
        seq: &[Token],
        fonts: &mut ScopeFonts,
        xid: i64,
        snap: &Snapshot,
        buffer: &mut Vec<Buffered>,
    ) -> Result<()> {
        let Some(f) = self.find_font(st, fonts).cloned() else {
            return Ok(());
        };
        let b = &f.backend;
        let matrix = mul(st.tm, st.ctm);
        let scale = st.tz * 0.01;
        let cs = st.tc * scale;
        let ws = if b.multibyte { 0. } else { st.tw * scale };
        let dx = 0.001 * st.size * scale;
        let mut pos = st.line;
        let mut need = false;
        let render_mode = ir::SourceRenderMode::from_pdf_mode(st.mode);
        let fill_white = st.fill_color.is_white_like();
        let stroke_white = st.stroke_color.is_white_like();
        let (eff_alpha, white_text) = match st.mode {
            0 | 4 => (st.ca, fill_white),
            1 | 5 => (st.ca_stroke, stroke_white),
            2 | 6 => (st.ca.max(st.ca_stroke), fill_white && stroke_white),
            _ => (st.ca, fill_white),
        };
        let ca_zero = eff_alpha <= 0.0;
        for t in seq {
            match t {
                Token::Int(_) | Token::Real(_) => {
                    let i = if b.vertical { 1 } else { 0 };
                    pos[i] -= t.number()? * dx;
                    need = true
                }
                Token::Str(bytes, _) => {
                    for cid in b.decode(bytes) {
                        let i = if b.vertical { 1 } else { 0 };
                        if need {
                            pos[i] += cs
                        }
                        let m = translate(matrix, pos);
                        let adv = b.width_with_policy(cid, self.pdf.parser_policy.as_ref())?
                            * st.size
                            * scale;
                        ir::known_wrong!(
                            id = "H13",
                            stage = "Parser",
                            summary = "Drops render mode 7 characters completely and filters out visual_roundtrip mode 3 or non-0/90-deg rotated characters while consuming render_order",
                            stage2_note = "Model SourceRenderMode explicitly in CharacterPayload instead of dropping glyphs at parse time",
                        );
                        if st.mode != 7 {
                            let decode = b.decode_unicode_with_policy(
                                cid,
                                self.pdf.parser_policy.as_ref(),
                            )?;
                            let (ll, ur) = if b.vertical {
                                let (vx, vy) = b.displacement(cid)?;
                                let vx = vx.map(|x| x * st.size * 0.001).unwrap_or(st.size * 0.5);
                                let vy = (1000. - vy) * st.size * 0.001;
                                ([-vx, vy + st.rise + adv], [-vx + st.size, vy + st.rise])
                            } else {
                                let descent = 0.0 * 0.001 * st.size;
                                ([0., descent + st.rise], [adv, descent + st.rise + st.size])
                            };
                            let a = pt(m, ll);
                            let z = pt(m, ur);
                            let bbox = [
                                a[0].min(z[0]),
                                a[1].min(z[1]),
                                a[0].max(z[0]),
                                a[1].max(z[1]),
                            ];
                            let size = if b.vertical || m[0] == 0. {
                                bbox[2] - bbox[0]
                            } else {
                                bbox[3] - bbox[1]
                            };
                            let size = size
                                * b.type3_metrics
                                    .as_ref()
                                    .filter(|_| f.xref != 0)
                                    .map(|m| m.em_height)
                                    .unwrap_or(1.);
                            let rotation = m[1].atan2(m[0]).to_degrees();
                            let order = self.order(); // Even filtered chars consume render order.
                            if (!self
                                .config
                                .visual_roundtrip_mode
                                || st.mode != 3)
                                && ((-0.1..=0.1).contains(&rotation)
                                    || (89.9..=90.1).contains(&rotation))
                            {
                                let clipped = if st.has_clip {
                                    match st.clip_bbox {
                                        Some(cb) => {
                                            (cb[2] - cb[0]) <= 0.1
                                                || (cb[3] - cb[1]) <= 0.1
                                                || !ocr_signals::boxes_intersect(cb, bbox)
                                        }
                                        None => true,
                                    }
                                } else {
                                    false
                                };
                                buffer.push(Buffered::Char {
                                    bbox,
                                    size,
                                    advance: adv,
                                    cid,
                                    decode,
                                    inferred_equal: b.inferred_equals.binary_search(&cid).is_ok(),
                                    // The decoding backend for a missing resource has no
                                    // usable PDF font key. Preserve that fact in the style.
                                    font: if f.name == "UNKNOW" && f.xref == 0 {
                                        None
                                    } else {
                                        Some(tokens::canonical_name(st.font.as_deref().unwrap_or(&f.name)))
                                    },
                                    font_descent: self
                                        .projected_descents
                                        .get(&(xid, f.name.clone()))
                                        .copied()
                                        .unwrap_or(0.),
                                    font_xref: f.xref,
                                    vertical: m[0] == 0. && m[3] == 0.,
                                    xid,
                                    order,
                                    snap: snap.clone(),
                                    render_mode,
                                    visibility: ir::SourceVisibilitySignals {
                                        ca_zero,
                                        white_text,
                                        clipped,
                                        occluded_by_bg: false,
                                    },
                                    tm: st.tm,
                                    horizontal_aspect: if !b.vertical
                                        && m[1] == 0.0
                                        && m[2] == 0.0
                                        && m[3] > 0.0
                                    {
                                        let aspect = m[0] * scale / m[3];
                                        (aspect.is_finite()
                                            && aspect > 0.0
                                            && (aspect - 1.0).abs() > 1e-6)
                                            .then_some(aspect)
                                    } else {
                                        None
                                    },
                                })
                            } else {
                                buffer.push(Buffered::FilteredChar);
                            }
                        }
                        pos[i] += adv;
                        if cid == 32 && ws != 0. {
                            pos[i] += ws
                        }
                        need = true
                    }
                }
                _ => {
                    return Err(Error::new(
                        "ValueError",
                        "Expected string or numeric text segment",
                    ));
                }
            }
        }
        Ok(())
    }
    // A separate slash or third bar may be painted before or after the glyph.
    // Do not promote such a composite to a standalone text '='. Only inferred
    // glyphs enter this check, never symbols supplied by the document's map.
    pub(super) fn check_overprinted_equals(&mut self) {
        if self.inferred_equals.is_empty() { return; }
        let chars = &mut self.ungrouped_characters;
        for (index, text_index) in self.inferred_equals.drain(..) {
            let ir::ParserCharacterPayload::SourceGlyph { visual_bbox: b, .. } = chars[index].payload();
            let x = (b.x + b.x2) * 0.5;
            let y = (b.y + b.y2) * 0.5;
            let w = b.x2 - b.x;
            let h = b.y2 - b.y;
            let drawn = self.curves.iter().any(|curve| {
                // The CTM has already projected both boxes into page space.
                // An overprint may come from a parent or sibling Form XObject.
                let line = curve.bounding_box();
                let width = line.x2 - line.x;
                let height = line.y2 - line.y;
                // A short underline can sit below the ink. Scale the distance
                // with the glyph, retaining flat_curve_formula_score's 4 pt
                // reach for small text. Exclude long table rules and slashes.
                let overlap = line.x2.min(b.x2) - line.x.max(b.x);
                let underline = height <= 2. && width > 2. * height
                    && overlap >= 0.85 * width.max(w)
                    && (line.y + line.y2) * 0.5 >= b.y - (1.25 * h).max(4.);
                line.x <= x && x <= line.x2 && width <= 1.5 * w
                    && line.y <= b.y2 + h && (line.y2 >= b.y - h || underline) && height <= 4. * h
                    && matches!(curve.kind(), ir::CurveKind::Path { .. })
            });
            let printed = chars.iter().enumerate().any(|(i, ch)| {
                if i == index { return false; }
                let ir::ParserCharacterPayload::SourceGlyph { visual_bbox: r,
                    render_mode, visibility, decode, .. } = ch.payload();
                r.x <= x && x <= r.x2 && r.y <= y && y <= r.y2
                    && !visibility.ca_zero && !visibility.clipped
                    && *render_mode != ir::SourceRenderMode::Invisible
                    && !matches!(decode, ir::UnicodeDecodeStatus::Decoded { text } if text == "=" || text.trim().is_empty())
            });
            if drawn || printed {
                let ir::ParserCharacterPayload::SourceGlyph { cid, decode, .. } = chars[index].payload_mut();
                *decode = ir::UnicodeDecodeStatus::FallbackCid { cid: *cid as u32 };
                self.valid_text.last_mut().unwrap()[text_index] = format!("(cid:{cid})");
            }
        }
    }

    fn graphic(
        &mut self,
        snap: &Snapshot,
        target: Option<Matrix>,
    ) -> ir::GraphicStateId {
        let state = GraphicState::Chain {
            tail: snap.tail,
            target_ctm: if snap.has_ctm_aware {
                target.map(to_pdf_matrix)
            } else {
                None
            },
        };
        if let Some(id) = self.pool.find(&self.graphic_states, &state) {
            return id;
        }
        let hash = pool::GraphicPool::hash(&state);
        let id = self.graphic_states.push(state);
        self.pool.insert(hash, id);
        id
    }
    // Commit each completed subtree immediately. Keeping Inline<Box<Node>>
    // until document finalization pads every path to the largest schema payload
    // and makes the temporary tree coexist with the final table/typed Arcs.
    pub(super) fn flush(
        &mut self,
        buffer: &mut Vec<Buffered>,
        expansion: &mut expansion::Expansion,
    ) -> Result<()> {
        for item in buffer.drain(..) {
            match item {
                Buffered::FilteredChar => continue,
                Buffered::Char {
                    bbox,
                    size,
                    advance,
                    cid,
                    decode,
                    inferred_equal,
                    font,
                    font_descent,
                    font_xref,
                    vertical,
                    xid,
                    order,
                    snap,
                    render_mode,
                    visibility,
                    tm,
                    horizontal_aspect,
                } => {
                    let valid_text_entry = decode
                        .clone()
                        .unwrap_or_else(|| format!("(cid:{cid})"));
                    self.valid_text.last_mut().unwrap().push(valid_text_entry);
                    let gs = self.graphic(&snap, None);
                    let descent = font_descent * size / 1000.;
                    let mut vb = if vertical {
                        [bbox[0] - descent, bbox[1], bbox[2] - descent, bbox[3]]
                    } else {
                        [bbox[0], bbox[1] + descent, bbox[2], bbox[3] + descent]
                    };
                    if let Some(b) = self.character_bbox(xid, font_xref, cid)? {
                        let factor = 1. / 1000. * size;
                        let ll = [bbox[0] + b[0] * factor, bbox[1] + b[1] * factor];
                        let ur = [bbox[0] + b[2] * factor, bbox[1] + b[3] * factor];
                        // A real outline can be smaller than one square point. Using the
                        // font-wide descent instead can move it onto another line.
                        if ur[0] > ll[0] && ur[1] > ll[1]
                            && ll.iter().chain(&ur).all(|v| v.is_finite())
                        {
                            vb = [ll[0], ll[1], ur[0], ur[1]]
                        }
                    }
                    if size == 0. {
                        continue;
                    }
                    let style = self.styles.push(ir::CharacterStyle {
                        graphic_state: gs,
                        font_key: font,
                        font_size: Some(size),
                    });
                    let decode_status = match decode {
                        Some(text) => ir::UnicodeDecodeStatus::Decoded {
                            text: if is_space(&text) { " ".into() } else { text },
                        },
                        None => ir::UnicodeDecodeStatus::FallbackCid { cid },
                    };
                    let render_order = ir::RenderOrder::Original { order, sub: 0 };
                    let link_anchor_id = self
                        .page_links
                        .iter()
                        .filter_map(|anchor| {
                            let coverage = anchor.glyph_coverage(vb);
                            (coverage > 0.).then_some((coverage, anchor.1))
                        })
                        .max_by(|left, right| left.0.total_cmp(&right.0))
                        .map(|(_, id)| id);
                    let debug = self.config.visual_roundtrip_mode;
                    // The source matrix scale is diagnostic in visual roundtrip mode;
                    // otherwise only preserve non-default horizontal aspect.
                    let horizontal_aspect = if debug {
                        Some(tm[0])
                    } else {
                        horizontal_aspect
                    };
                    let ch = ir::ParserCharacter::new(
                        link_anchor_id,
                        horizontal_aspect,
                        style,
                        to_bbox(bbox),
                        render_order,
                        advance,
                        vertical,
                        None,
                        false,
                        ir::ParserCharacterPayload::SourceGlyph {
                            cid: cid as i64,
                            decode: decode_status,
                            visual_bbox: to_bbox(vb),
                            scope: to_render_scope(xid),
                            render_mode,
                            visibility,
                        },
                    );
                    if inferred_equal {
                        self.inferred_equals.push((self.ungrouped_characters.len(),
                            self.valid_text.last().unwrap().len() - 1));
                    }
                    self.ungrouped_characters.push(ch);
                }
                Buffered::Curve {
                    path,
                    primitive,
                    ctm,
                    xid,
                    order,
                    snap,
                    clip_id,
                    stroke,
                    fill,
                    evenodd,
                } => {
                    if !self.config.enable_graphic_element_process {
                        continue;
                    }
                    self.charge_clip_output(clip_id, expansion, None)?;
                    let first_pt = match path[0] {
                        ir::PathOp::MoveTo(p)
                        | ir::PathOp::LineTo(p)
                        | ir::PathOp::CurveTo { c1: p, .. }
                        | ir::PathOp::CurveToV { c2: p, .. }
                        | ir::PathOp::CurveToY { c1: p, .. } => [p.x, p.y],
                        ir::PathOp::ClosePath => [0.0, 0.0],
                    };
                    let mut pts = Vec::with_capacity(path.len());
                    for op in &path {
                        let p = match *op {
                            ir::PathOp::MoveTo(p)
                            | ir::PathOp::LineTo(p)
                            | ir::PathOp::CurveTo { to: p, .. }
                            | ir::PathOp::CurveToV { to: p, .. }
                            | ir::PathOp::CurveToY { to: p, .. } => [p.x, p.y],
                            ir::PathOp::ClosePath => first_pt,
                        };
                        pts.push(pt(ctm, p));
                    }
                    if path.len() > 3
                        && matches!(path[path.len() - 2], ir::PathOp::LineTo(_))
                        && matches!(path[path.len() - 1], ir::PathOp::ClosePath)
                        && pts[pts.len() - 2] == pts[0]
                    {
                        pts.pop();
                    }
                    let bbox = bounds(pts.into_iter());
                    let gs = self.graphic(&snap, Some(ctm));
                    let curve_ctm = self.curve_ctm(ctm);
                    let primitive_rect = primitive.map(|args| [args[0], args[1], args[2], args[3]]);
                    self.curves.push(ir::ParserCurve::new(
                        to_bbox(bbox),
                        gs,
                        clip_id,
                        to_render_scope(xid),
                        ir::RenderOrder::Original { order, sub: 0 },
                        curve_ctm,
                        ir::CurveKind::Path {
                            fill_background: fill,
                            stroke_path: stroke,
                            evenodd,
                            primitive_rect,
                            segments: path,
                            render_in_normal_mode: true,
                        },
                    ));
                }
                Buffered::Shading {
                    name,
                    ctm,
                    xid,
                    order,
                    snap,
                    clip_id,
                } => {
                    if !self.config.enable_graphic_element_process {
                        continue;
                    }
                    self.charge_clip_output(clip_id, expansion, None)?;
                    let gs = self.graphic(&snap, Some(ctm));
                    let curve_ctm = self.curve_ctm(ctm);
                    self.curves.push(ir::ParserCurve::new(
                        to_bbox([0.; 4]),
                        gs,
                        clip_id,
                        to_render_scope(xid),
                        ir::RenderOrder::Original { order, sub: 0 },
                        curve_ctm,
                        ir::CurveKind::Shading { name },
                    ));
                }
            }
        }
        Ok(())
    }
    pub(super) fn form(
        &mut self,
        ctm: Matrix,
        xid: i64,
        name: &str,
        bbox: [f64; 4],
        matrix: Matrix,
        snap: &Snapshot,
        clip_id: Option<ir::ClipId>,
        text_clip: Option<ir::TextClip>,
        target_xobj_id: Option<ir::XobjId>,
        image_mask: bool,
    ) -> Result<()> {
        let combined = mul(matrix, ctm);
        let b = bounds(
            [
                [bbox[0], bbox[1]],
                [bbox[0] + bbox[2], bbox[1]],
                [bbox[0], bbox[1] + bbox[3]],
                [bbox[0] + bbox[2], bbox[1] + bbox[3]],
            ]
            .into_iter()
            .map(|p| pt(combined, p)),
        );
        let gs = self.graphic(snap, Some(ctm));
        let order = self.order();
        self.forms.push(ir::ParserFormInstance::new(
            to_bbox(b),
            gs,
            clip_id,
            text_clip,
            to_pdf_matrix(ctm),
            if image_mask {
                ir::FormPayload::StencilRef { name: name.into() }
            } else {
                ir::FormPayload::XobjRef { name: name.into(), target_xobj_id }
            },
            to_render_scope(xid),
            ir::RenderOrder::Original { order, sub: 0 },
        ));
        Ok(())
    }
    pub(super) fn inline_image(
        &mut self,
        ctm: Matrix,
        xid: i64,
        snap: &Snapshot,
        clip_id: Option<ir::ClipId>,
        params: &[(String, Token)],
        data: &[u8],
    ) -> Result<()> {
        let structured_params = params
            .iter()
            .map(|(k, v)| (tokens::decode_name(k), token_to_inline_value(v)))
            .collect();
        let b = bounds(
            [[0., 0.], [1., 0.], [0., 1.], [1., 1.]]
                .into_iter()
                .map(|p| pt(ctm, p)),
        );
        let gs = self.graphic(snap, Some(ctm));
        let order = self.order();
        self.forms.push(ir::ParserFormInstance::new(
            to_bbox(b),
            gs,
            clip_id,
            None,
            to_pdf_matrix(ctm),
            ir::FormPayload::InlineImage {
                params: structured_params,
                data: data.to_vec(),
            },
            to_render_scope(xid),
            ir::RenderOrder::Original { order, sub: 0 },
        ));
        Ok(())
    }
}

fn token_to_inline_value(token: &Token) -> ir::InlineImageValue {
    match token {
        Token::Int(n) => ir::InlineImageValue::Int(*n),
        Token::Real(n) => ir::InlineImageValue::Real(*n),
        Token::Name(n) => ir::InlineImageValue::Name(tokens::decode_name(n)),
        Token::Str(bytes, _) => ir::InlineImageValue::Bytes(bytes.clone()),
        Token::Array(items) => {
            ir::InlineImageValue::Array(items.iter().map(token_to_inline_value).collect())
        }
        Token::Dict(entries) => ir::InlineImageValue::Dict(
            entries
                .iter()
                .map(|(k, v)| (tokens::decode_name(k), token_to_inline_value(v)))
                .collect(),
        ),
        Token::Word(w) => ir::InlineImageValue::Keyword(w.clone()),
        Token::Inline(..) => ir::InlineImageValue::Keyword(token.pdf()),
    }
}

// Compensated sum of two squares, followed by a square-root correction.
// Python math.hypot uses compensated arithmetic rather than the platform hypot.
#[cfg(test)]
fn python_hypot(a: f64, b: f64) -> f64 {
    let max = a.abs().max(b.abs());
    if a.is_infinite() || b.is_infinite() {
        return f64::INFINITY;
    }
    if !a.is_finite() || !b.is_finite() {
        return f64::NAN;
    }
    if max == 0. {
        return 0.;
    }
    let exponent = ((max.to_bits() >> 52) & 2047) as i32 - 1023;
    let scale = 2f64.powi(-exponent.clamp(-1022, 1022));
    let x = a * scale;
    let y = b * scale;
    let xx = x * x;
    let yy = y * y;
    let sum = xx + yy;
    let z = sum - xx;
    let error = (xx - (sum - z)) + (yy - z) + x.mul_add(x, -xx) + y.mul_add(y, -yy);
    let h = sum.sqrt();
    let correction = h.mul_add(-h, sum) + error;
    (h + correction / (2. * h)) / scale
}
fn is_space(s: &str) -> bool {
    crate::valid_text::is_space(s)
}

#[test]
fn tagged_line_breaks_preserve_the_drawn_hyphen_and_ignore_ambiguous_spans() {
    use lopdf::{Stream, StringFormat, dictionary};
    let mut pdf = Pdf::new();
    let pages = pdf.new_object_id();
    let page = pdf.new_object_id();
    let font = pdf.add_object(dictionary! {"Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica"});
    let contents = pdf.add_object(Stream::new(Dictionary::new(), br#"
        BT /F 10 Tf 20 90 Td (indepen) Tj ET
        /P <</MCID 1>> BDC BT /F 10 Tf 53 90 Td (-) Tj ET EMC
        BT /F 10 Tf 20 77 Td (dently inverse-) Tj ET
        BT /F 10 Tf 20 64 Td (design) Tj /Span <</ActualText <FEFF00AD>>> BDC [(-)] TJ EMC ET
        BT /F 10 Tf 20 51 Td (ers) Tj /P <</MCID 2>> BDC (-) Tj EMC ET
        BT /F 10 Tf 20 38 Td (test) Tj /P <</MCID 3>> BDC (x-) Tj EMC ET
        BT /F 10 Tf 20 25 Td (end) Tj /Span /Soft BDC /Artifact BMC (-) Tj EMC EMC ET
        BT /F 10 Tf 20 12 Td (pre) Tj /Span <</MCID 4 /ActualText <FEFF002D>>> BDC (-) Tj EMC ET
    "#.to_vec()));
    pdf.set_object(page, dictionary! {"Type" => "Page", "Parent" => pages, "Contents" => contents, "StructParents" => 7});
    pdf.set_object(pages, dictionary! {
        "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1,
        "MediaBox" => vec![0.into(), 0.into(), 200.into(), 120.into()],
        "Resources" => dictionary! {
            "Font" => dictionary! {"F" => font},
            "Properties" => dictionary! {"Soft" => dictionary! {
                "ActualText" => Object::String(vec![0xef, 0xbb, 0xbf, 0xc2, 0xad], StringFormat::Hexadecimal),
            }},
        },
    });
    let mut indices = vec![Object::Null];
    for (id, owner) in [(1, page), (2, pages), (3, page), (4, page)] {
        indices.push(pdf.add_object(dictionary! {
            "S" => "Span", "Pg" => owner, "K" => id,
            "ActualText" => Object::String(vec![0xfe, 0xff, 0, 0xad], StringFormat::Hexadecimal),
        }).into());
    }
    let array = pdf.add_object(indices);
    let leaf = pdf.add_object(dictionary! {"Limits" => vec![7.into(), 7.into()], "Nums" => vec![7.into(), array.into()]});
    let tree = pdf.add_object(dictionary! {"Kids" => vec![leaf.into()]});
    let structure = pdf.add_object(dictionary! {"ParentTree" => tree});
    let catalog = pdf.add_object(dictionary! {"Type" => "Catalog", "Pages" => pages, "StructTreeRoot" => structure});
    pdf.trailer.set("Root", catalog);
    let path = std::env::temp_dir().join(format!("tagged-breaks-{}.pdf", std::process::id()));
    pdf.save(&path).unwrap();
    let parsed = parse(&path, Config { pages: Some(vec![0]), ..Config::default() }).unwrap();
    let glyphs = parsed.document.pages()[0].ungrouped_characters();
    let marks = glyphs.iter().filter_map(|g| match g.payload() {
        ir::ParserCharacterPayload::SourceGlyph { cid: 45, decode: ir::UnicodeDecodeStatus::Decoded { text }, .. } => Some(text.as_str()),
        _ => None,
    }).collect::<Vec<_>>();
    assert_eq!(marks, ["\u{ad}", "-", "\u{ad}", "-", "-", "\u{ad}", "-"]);
    assert_eq!(glyphs[7].bounding_box().x, 53.);
}

#[cfg(test)]
#[derive(Default)]
struct StructureWarnings(Vec<String>);

#[cfg(test)]
impl ParseObserver for StructureWarnings {
    fn structure_warning(&mut self, message: &str) {
        self.0.push(message.to_owned());
    }
}

#[test]
fn structure_warnings_distinguish_missing_marks_from_broken_references() {
    use lopdf::{Stream, StringFormat, dictionary};
    let mut pdf = Pdf::new();
    let pages = pdf.new_object_id();
    let page = pdf.new_object_id();
    let font = pdf.add_object(dictionary! {"Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica"});
    let contents = pdf.add_object(Stream::new(Dictionary::new(), br#"
        BT /F 10 Tf 20 90 Td (inverse-design 3-2) Tj ET
        BT /F 10 Tf 20 70 Td /Span <</MCID 0>> BDC (-) Tj EMC /Span <</MCID 1>> BDC (-) Tj EMC ET
        BT /F 10 Tf 20 50 Td /Span /Test BDC (-) Tj EMC /Span /Hard BDC (-) Tj EMC ET
    "#.to_vec()));
    pdf.set_object(pages, dictionary! {
        "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1,
        "MediaBox" => vec![0.into(), 0.into(), 200.into(), 120.into()],
    });
    let soft = Object::String(vec![0xfe, 0xff, 0, 0xad], StringFormat::Hexadecimal);
    let span = pdf.add_object(dictionary! {"K" => 1, "Pg" => page, "ActualText" => soft.clone()});
    let tree = pdf.new_object_id();
    let catalog = pdf.new_object_id();
    pdf.trailer.set("Root", catalog);
    for (case, expected, warning) in [
        ("untagged", "------", ""),
        ("no-root", "------", ""),
        ("no-parent-tree", "------", ""),
        ("empty-slot", "---\u{ad}--", ""),
        ("broken-root", "------", "StructTreeRoot"),
        ("broken-tree", "------", "ParentTree"),
        ("broken-span", "---\u{ad}--", "MCID 0"),
        ("broken-text", "---\u{ad}--", "ActualText"),
        ("array-k", "---\u{ad}--", ""),
        ("other-pages", "------", ""),
        ("null-limits", "---\u{ad}--", ""),
        ("bad-limits", "------", "Limits"),
        ("reversed-limits", "------", "Limits"),
        ("bad-nums", "---\u{ad}--", "Nums"),
        ("wrong-parents", "------", "StructParents"),
        ("cycle", "------", "cycle"),
        ("named-soft", "---\u{ad}\u{ad}-", ""),
        ("named-mcid", "---\u{ad}\u{ad}-", ""),
        ("named-missing", "---\u{ad}--", "Test"),
        ("named-broken", "---\u{ad}--", "Test"),
        ("named-wrong-type", "---\u{ad}--", "Test"),
        ("named-broken-text", "---\u{ad}--", "Test"),
        ("named-bad-mcid", "---\u{ad}--", "Test"),
    ] {
        let mut properties = dictionary! {"Hard" => dictionary! {"MCID" => 1, "ActualText" => Object::string_literal("-")}};
        match case {
            "named-soft" => properties.set("Test", dictionary! {"ActualText" => soft.clone()}),
            "named-mcid" => properties.set("Test", dictionary! {"MCID" => 1}),
            "named-missing" => {}
            "named-broken" => properties.set("Test", (999, 0)),
            "named-wrong-type" => properties.set("Test", dictionary! {"ActualText" => 42}),
            "named-broken-text" => properties.set("Test", dictionary! {"ActualText" => (999, 0), "MCID" => 1}),
            "named-bad-mcid" => properties.set("Test", dictionary! {"MCID" => "invalid"}),
            _ => properties.set("Test", Dictionary::new()),
        }
        let mut page_dict = dictionary! {
            "Type" => "Page", "Parent" => pages, "Contents" => contents,
            "Resources" => dictionary! {"Font" => dictionary! {"F" => font}, "Properties" => properties},
        };
        match case {
            "untagged" => {}
            "wrong-parents" => page_dict.set("StructParents", "Bad"),
            _ => page_dict.set("StructParents", 7),
        }
        pdf.set_object(page, page_dict);
        let first = match case {
            "broken-span" => Object::Reference((999, 0)),
            "broken-text" => dictionary! {"K" => 0, "Pg" => page, "ActualText" => (999, 0)}.into(),
            "array-k" => dictionary! {"K" => vec![0.into()], "Pg" => page, "ActualText" => soft.clone()}.into(),
            _ => Object::Null,
        };
        let parents = Object::Array(vec![first, span.into()]);
        let node = match case {
            "cycle" => dictionary! {"Kids" => vec![tree.into()]},
            "other-pages" => dictionary! {"Limits" => vec![8.into(), 9.into()], "Nums" => (999, 0)},
            "null-limits" => dictionary! {"Limits" => Object::Null, "Nums" => vec![7.into(), parents]},
            "bad-limits" => dictionary! {"Limits" => vec![7.into()], "Nums" => vec![7.into(), parents]},
            "reversed-limits" => dictionary! {"Limits" => vec![8.into(), 7.into()], "Nums" => vec![7.into(), parents]},
            "bad-nums" => dictionary! {"Nums" => vec![7.into(), parents, 8.into()]},
            _ => dictionary! {"Nums" => vec![7.into(), parents]},
        };
        pdf.set_object(tree, node);
        let mut root = dictionary! {"Type" => "Catalog", "Pages" => pages};
        match case {
            "untagged" | "no-root" => {}
            "no-parent-tree" => root.set("StructTreeRoot", Dictionary::new()),
            "broken-root" => root.set("StructTreeRoot", (999, 0)),
            "broken-tree" => root.set("StructTreeRoot", dictionary! {"ParentTree" => (999, 0)}),
            _ => root.set("StructTreeRoot", dictionary! {"ParentTree" => tree}),
        }
        pdf.set_object(catalog, root);
        let path = std::env::temp_dir().join(format!("marks-{case}-{}.pdf", std::process::id()));
        pdf.save(&path).unwrap();
        let mut warnings = StructureWarnings::default();
        let parsed = parse_observed(&path, Config::default(), &mut warnings).unwrap();
        let glyphs = parsed.document.pages()[0].ungrouped_characters();
        let marks = glyphs.iter().filter_map(|g| match g.payload() {
            ir::ParserCharacterPayload::SourceGlyph { cid: 45, decode: ir::UnicodeDecodeStatus::Decoded { text }, .. } => Some(text.as_str()),
            _ => None,
        }).collect::<String>();
        assert_eq!(marks, expected, "{case}");
        assert_eq!(warnings.0.len(), usize::from(!warning.is_empty()), "{case} {:?}", warnings.0);
        if let [message] = warnings.0.as_slice() {
            assert!(message.contains(warning), "{case} {message}");
            if case.contains("broken") {
                assert!(message.contains("999 0"), "{case} {message}");
            }
        }
    }
}

#[test]
fn unmarked_content_preserves_real_hyphens_and_propagates_parse_failures() {
    use lopdf::{Stream, dictionary};
    let mut pdf = Pdf::new();
    let pages = pdf.new_object_id();
    let font = pdf.add_object(dictionary! {"Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica"});
    let contents = pdf.add_object(Stream::new(Dictionary::new(), b"BT /F 10 Tf 20 90 Td (inverse-design 3-2) Tj ET".to_vec()));
    let page = pdf.add_object(dictionary! {"Type" => "Page", "Parent" => pages, "Contents" => contents});
    pdf.set_object(pages, dictionary! {
        "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1,
        "MediaBox" => vec![0.into(), 0.into(), 200.into(), 120.into()],
        "Resources" => dictionary! {"Font" => dictionary! {"F" => font}},
    });
    let catalog = pdf.add_object(dictionary! {"Type" => "Catalog", "Pages" => pages});
    pdf.trailer.set("Root", catalog);
    let path = std::env::temp_dir().join(format!("unmarked-{}.pdf", std::process::id()));
    pdf.save(&path).unwrap();
    let mut warnings = StructureWarnings::default();
    let parsed = parse_observed(&path, Config::default(), &mut warnings).unwrap();
    let text = parsed.document.pages()[0].ungrouped_characters().iter().filter_map(|g| match g.payload() {
        ir::ParserCharacterPayload::SourceGlyph { decode: ir::UnicodeDecodeStatus::Decoded { text }, .. } => Some(text.as_str()),
        _ => None,
    }).collect::<String>();
    assert_eq!(text, "inverse-design 3-2");
    pdf.set_object(contents, Stream::new(Dictionary::new(), b"BT (unfinished".to_vec()));
    let broken = path.with_extension("broken.pdf");
    pdf.save(&broken).unwrap();
    let error = parse_observed(&broken, Config::default(), &mut warnings).err().unwrap();
    assert_eq!(error.kind, "TokenizerError");
    let error = parse_observed(path.join("missing.pdf"), Config::default(), &mut warnings).err().unwrap();
    assert_eq!(error.kind, "FileDataError");
    assert!(warnings.0.is_empty());
}

#[test]
fn structure_warnings_never_downgrade_resource_or_io_errors() {
    let mut warnings = StructureWarnings::default();
    let limit = Policy::default().overflow(lopdf::resource::Limit::DecodedStreamBytes);
    let error = report_structure_error(&mut warnings, format_args!("/ParentTree"), limit).unwrap_err();
    assert_eq!(Error::from(error).kind, "ParserResourceLimitError");
    let io = std::io::Error::other("unreadable");
    let error = report_structure_error(&mut warnings, format_args!("/ParentTree"), io.into()).unwrap_err();
    assert!(matches!(error, lopdf::Error::IO(_)));
    assert!(warnings.0.is_empty());
}

#[test]
fn small_outlines_survive_font_reuse() {
    use lopdf::{Stream, dictionary};

    let mut pdf = Pdf::new();
    let pages = pdf.new_object_id();
    let font = pdf.add_object(dictionary! {
        "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica",
    });
    let content = pdf.add_object(Stream::new(
        Dictionary::new(),
        b"BT /F 8 Tf 20 60 Td (. A) Tj ET".to_vec(),
    ));
    let kids: Vec<Object> = (0..2)
        .map(|_| {
            pdf.add_object(dictionary! {
                "Type" => "Page", "Parent" => pages, "Contents" => content,
            })
            .into()
        })
        .collect();
    pdf.set_object(pages, dictionary! {
        "Type" => "Pages", "Kids" => kids, "Count" => 2,
        "MediaBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
        "Resources" => dictionary! { "Font" => dictionary! { "F" => font } },
    });
    let catalog = pdf.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
    pdf.trailer.set("Root", catalog);

    for pages in [Some(vec![1]), None] {
        let config = Config { pages, ..Config::default() };
        let result = parse_loaded(pdf.clone(), config, &mut NoObserver).unwrap();
        let page = result.document.pages().last().unwrap();
        let chars = page.ungrouped_characters();
        let ink = |index: usize| {
            let ir::ParserCharacterPayload::SourceGlyph { visual_bbox, .. } = chars[index].payload();
            *visual_bbox
        };
        // Helvetica period [87, 0, 191, 106] occupies less than one square point at 8 pt.
        let dot = ink(0);
        assert!((dot.x - 20.696).abs() < 1e-9, "{dot:?}");
        assert!((dot.x2 - 21.528).abs() < 1e-9);
        assert!((dot.y - 60.0).abs() < 1e-9);
        assert!((dot.y2 - 60.848).abs() < 1e-9);
        // A blank has no outline. Retain its fallback dimensions and the larger A's ink.
        let space = ink(1);
        if result.document.pages().len() == 1 {
            assert!((space.y - 58.344).abs() < 1e-9); // Helvetica descent of -207.
        }
        assert!((space.y2 - space.y - 8.0).abs() < 1e-9);
        assert!((space.x2 - space.x - 2.224).abs() < 1e-9);
        assert!((ink(2).y2 - 65.744).abs() < 1e-9);
    }
}
