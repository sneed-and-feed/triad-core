#![forbid(unsafe_code)]
//! Zero-dependency compiled Verus parity harness for `triad-core`.
//!
//! Links directly against the `verus --compile` artifact (`libtriad_verus.rlib`) and
//! executes the exact verified Rust functions against all 320 golden vectors in
//! `results/triad_golden_vectors.json` exported from constructive Lean 4.36.

extern crate triad_verus;

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::process;

use triad_verus::arena_proofs::{check_triad_arena_layout, TRIAD_ARENA_EXACT_BYTES};
use triad_verus::morse_proofs::{
    eval_i_morse_i32, step_triad_morse_int, TriadMorseIntState, TRIAD_MORSE_PENDING_IMPULSE,
};
use triad_verus::pathion_proofs::{
    cd_mul_recursive_i64, pathion_accum_i64, pathion_conj_saturating, pathion_q88_mul,
    verify_pathion_recursive_eq_table, PATHION_Q88_SATURATING, PATHION_Q88_WRAPPING,
};

#[derive(Debug, Clone)]
enum JsonVal {
    Null,
    Bool(bool),
    I64(i64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_obj(&self) -> &BTreeMap<String, JsonVal> {
        match self {
            JsonVal::Obj(m) => m,
            other => panic!("expected JSON object, got {other:?}"),
        }
    }

    fn as_arr(&self) -> &[JsonVal] {
        match self {
            JsonVal::Arr(a) => a,
            other => panic!("expected JSON array, got {other:?}"),
        }
    }

    fn as_str(&self) -> &str {
        match self {
            JsonVal::Str(s) => s,
            other => panic!("expected JSON string, got {other:?}"),
        }
    }

    fn as_i64(&self) -> i64 {
        match self {
            JsonVal::I64(n) => *n,
            other => panic!("expected JSON integer, got {other:?}"),
        }
    }

    fn as_bool(&self) -> bool {
        match self {
            JsonVal::Bool(b) => *b,
            other => panic!("expected JSON bool, got {other:?}"),
        }
    }

    fn get(&self, key: &str) -> &JsonVal {
        self.as_obj()
            .get(key)
            .unwrap_or_else(|| panic!("missing JSON key `{key}`"))
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\n' | b'\r' | b'\t' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) {
        self.skip_ws();
        assert!(
            self.pos < self.bytes.len() && self.bytes[self.pos] == expected,
            "expected `{}` at byte {}",
            expected as char,
            self.pos
        );
        self.pos += 1;
    }

    fn parse_str(&mut self) -> String {
        self.expect_byte(b'"');
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return out;
            }
            if b == b'\\' {
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    other => out.push(other as char),
                }
            } else {
                out.push(b as char);
            }
        }
        panic!("unterminated JSON string");
    }

    fn parse_int(&mut self) -> i64 {
        self.skip_ws();
        let start = self.pos;
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'-' {
            self.pos += 1;
        }
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).expect("valid utf8 int");
        s.parse::<i64>().expect("valid i64")
    }

    fn parse_value(&mut self) -> JsonVal {
        match self.peek().expect("unexpected EOF") {
            b'{' => {
                self.pos += 1;
                let mut map = BTreeMap::new();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return JsonVal::Obj(map);
                }
                loop {
                    let k = self.parse_str();
                    self.expect_byte(b':');
                    let v = self.parse_value();
                    map.insert(k, v);
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            break;
                        }
                        other => panic!("unexpected token in object: {other:?}"),
                    }
                }
                JsonVal::Obj(map)
            }
            b'[' => {
                self.pos += 1;
                let mut arr = Vec::new();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return JsonVal::Arr(arr);
                }
                loop {
                    arr.push(self.parse_value());
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            break;
                        }
                        other => panic!("unexpected token in array: {other:?}"),
                    }
                }
                JsonVal::Arr(arr)
            }
            b'"' => JsonVal::Str(self.parse_str()),
            b't' => {
                assert_eq!(&self.bytes[self.pos..self.pos + 4], b"true");
                self.pos += 4;
                JsonVal::Bool(true)
            }
            b'f' => {
                assert_eq!(&self.bytes[self.pos..self.pos + 5], b"false");
                self.pos += 5;
                JsonVal::Bool(false)
            }
            b'n' => {
                assert_eq!(&self.bytes[self.pos..self.pos + 4], b"null");
                self.pos += 4;
                JsonVal::Null
            }
            b'-' | b'0'..=b'9' => JsonVal::I64(self.parse_int()),
            other => panic!("unexpected JSON byte: {}", other as char),
        }
    }
}

fn parse_i16_32(val: &JsonVal) -> [i16; 32] {
    let arr = val.as_arr();
    assert_eq!(arr.len(), 32);
    let mut out = [0i16; 32];
    for i in 0..32 {
        out[i] = i16::try_from(arr[i].as_i64()).expect("lane fits i16");
    }
    out
}

fn parse_i64_32(val: &JsonVal) -> [i64; 32] {
    let arr = val.as_arr();
    assert_eq!(arr.len(), 32);
    let mut out = [0i64; 32];
    for i in 0..32 {
        out[i] = arr[i].as_i64();
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 2 {
        eprintln!("Usage: {} <triad_golden_vectors.json>", args[0]);
        process::exit(2);
    }

    let raw = fs::read_to_string(&args[1]).expect("read golden vectors json");
    let mut parser = JsonParser::new(&raw);
    let root = parser.parse_value();

    // 1. Arena geometry parity
    let arenas = root.get("arenas");
    let expected_arena_bytes = arenas.get("triad_universal_arena_bytes").as_i64() as usize;
    assert_eq!(expected_arena_bytes, TRIAD_ARENA_EXACT_BYTES);
    assert_eq!(check_triad_arena_layout(), expected_arena_bytes);

    // 2. PathionQ88 vectors parity (table accum, recursive accum, saturating/wrapping mul, conj)
    let p_vecs = root.get("pathion_vectors").as_arr();
    assert!(p_vecs.len() >= 250, "expected >= 250 pathion vectors");
    for v in p_vecs {
        let id = v.get("id").as_str();
        let mode = v.get("mode").as_i64() as u32;
        assert!(mode == PATHION_Q88_SATURATING || mode == PATHION_Q88_WRAPPING);
        let a = parse_i16_32(v.get("a"));
        let b = parse_i16_32(v.get("b"));
        let expected_acc = parse_i64_32(v.get("expected_acc"));
        let expected_out = parse_i16_32(v.get("expected_out"));
        let expected_conj_a = parse_i16_32(v.get("expected_conj_a"));

        let got_acc = pathion_accum_i64(&a, &b);
        assert_eq!(got_acc, expected_acc, "pathion_accum_i64 mismatch on {id}");

        let got_rec_check = verify_pathion_recursive_eq_table(&a, &b);
        assert_eq!(got_rec_check, expected_acc, "verify_pathion_recursive_eq_table mismatch on {id}");

        let mut a64 = [0i64; 32];
        let mut b64 = [0i64; 32];
        let mut rec_out = [0i64; 32];
        for i in 0..32 {
            a64[i] = a[i] as i64;
            b64[i] = b[i] as i64;
        }
        cd_mul_recursive_i64(5, &a64, &b64, &mut rec_out);
        assert_eq!(rec_out, expected_acc, "cd_mul_recursive_i64 mismatch on {id}");

        let got_out = pathion_q88_mul(&a, &b, mode);
        assert_eq!(got_out, expected_out, "pathion_q88_mul mismatch on {id}");

        let got_conj = pathion_conj_saturating(&a);
        assert_eq!(got_conj, expected_conj_a, "pathion_conj_saturating mismatch on {id}");
    }

    // 3. Pure-integer 3-point Morse strict-extremum & 4-state transition parity
    let m_vecs = root.get("morse_vectors").as_arr();
    assert!(!m_vecs.is_empty());
    for v in m_vecs {
        let id = v.get("id").as_str();
        let vp = i32::try_from(v.get("v_prev").as_i64()).expect("v_prev i32");
        let vc = i32::try_from(v.get("v_curr").as_i64()).expect("v_curr i32");
        let vn = i32::try_from(v.get("v_next").as_i64()).expect("v_next i32");
        let expected_im = v.get("i_morse").as_i64() as i128;
        let expected_ext = v.get("is_strict_extremum").as_bool();
        let eps = v.get("eps").as_i64();
        let thresh_sq = v.get("thresh_sq").as_i64();
        let expected_verdict = v.get("expected_verdict").as_i64() as i32;

        let got_im = eval_i_morse_i32(vp, vc, vn);
        assert_eq!(got_im, expected_im, "i_morse mismatch on {id}");
        assert_eq!(got_im > 0, expected_ext, "strict extremum mismatch on {id}");

        let mut st = TriadMorseIntState {
            v_curr: vp,
            v_prev1: vp,
            v_prev2: vp,
            pending_v: vc,
            eps,
            thresh_sq,
            gate_status: TRIAD_MORSE_PENDING_IMPULSE,
            total_glints: 0,
            total_steps: 0,
            initialized: true,
        };
        let verdict = step_triad_morse_int(&mut st, vn);
        assert_eq!(verdict, expected_verdict, "morse verdict mismatch on {id}");
        assert_ne!(verdict, TRIAD_MORSE_PENDING_IMPULSE, "pending did not resolve on {id}");
    }

    println!(
        "[PASS] triad_verus compiled parity: {} pathion vectors + {} morse vectors + arena layout ({} B) verified bit-identically against Lean 4.36!",
        p_vecs.len(),
        m_vecs.len(),
        expected_arena_bytes
    );
}
