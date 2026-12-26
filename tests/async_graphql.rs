//! Integration tests for optional `async-graphql` 7.2 `ScalarType`, `InputType`, and `OutputType`.

#![cfg(feature = "async-graphql")]

use std::{
  future::Future,
  pin::pin,
  sync::Arc,
  task::{Context, Poll, Wake, Waker},
  thread::{self, Thread},
};

use async_graphql::{
  EmptyMutation, EmptySubscription, InputType, Object, OutputType, Request, ScalarType, Schema,
  Value, Variables, value,
};
use packvec::{
  Bytes, BytesMut, BytesMutN, BytesN, Utf8Bytes, Utf8BytesMut, Utf8BytesMutN, Utf8BytesN,
};

const WORD: usize = size_of::<usize>();
const TWO_WORDS: usize = 2 * WORD;

struct ThreadWaker(Thread);

impl Wake for ThreadWaker {
  fn wake(self: Arc<Self>) {
    self.0.unpark();
  }
}

fn block_on<F: Future>(future: F) -> F::Output {
  let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
  let mut cx = Context::from_waker(&waker);
  let mut future = pin!(future);
  loop {
    match future.as_mut().poll(&mut cx) {
      Poll::Ready(output) => return output,
      Poll::Pending => thread::park(),
    }
  }
}

fn binary(bytes: &[u8]) -> Value {
  Value::Binary(::bytes::Bytes::copy_from_slice(bytes))
}

#[test]
fn scalar_names_and_input_type_methods_are_consistent() {
  assert_eq!(<Bytes as InputType>::type_name(), "Bytes");
  assert_eq!(<Bytes as OutputType>::type_name(), "Bytes");
  assert_eq!(<Bytes as InputType>::qualified_type_name(), "Bytes!");
  assert_eq!(<BytesMut as InputType>::type_name(), "Bytes");
  assert_eq!(<BytesMut as OutputType>::type_name(), "Bytes");
  assert_eq!(<BytesN<WORD> as InputType>::type_name(), "Bytes");
  assert_eq!(<BytesMutN<WORD> as OutputType>::type_name(), "Bytes");

  assert_eq!(<Utf8Bytes as InputType>::type_name(), "String");
  assert_eq!(<Utf8Bytes as OutputType>::type_name(), "String");
  assert_eq!(<Utf8Bytes as InputType>::qualified_type_name(), "String!");
  assert_eq!(<Utf8BytesMut as InputType>::type_name(), "String");
  assert_eq!(<Utf8BytesMut as OutputType>::type_name(), "String");
  assert_eq!(<Utf8BytesN<WORD> as InputType>::type_name(), "String");
  assert_eq!(<Utf8BytesMutN<WORD> as OutputType>::type_name(), "String");

  let b = <Bytes as InputType>::parse(Some(binary(b"abc"))).unwrap();
  assert_eq!(b.as_slice(), b"abc");
  assert_eq!(<Bytes as InputType>::as_raw_value(&b), Some(&b));
  assert_eq!(<Bytes as InputType>::to_value(&b), binary(b"abc"));
  assert!(<Bytes as InputType>::parse(None).is_err());

  let bm = <BytesMut as InputType>::parse(Some(binary(b"xyz"))).unwrap();
  assert_eq!(bm.as_slice(), b"xyz");
  assert_eq!(<BytesMut as InputType>::as_raw_value(&bm), Some(&bm));
  assert_eq!(<BytesMut as InputType>::to_value(&bm), binary(b"xyz"));
  assert!(<BytesMut as InputType>::parse(None).is_err());

  let s = <Utf8Bytes as InputType>::parse(Some(Value::String("aé".into()))).unwrap();
  assert_eq!(s.as_str(), "aé");
  assert_eq!(<Utf8Bytes as InputType>::as_raw_value(&s), Some(&s));
  assert_eq!(
    <Utf8Bytes as InputType>::to_value(&s),
    Value::String("aé".into())
  );
  assert!(<Utf8Bytes as InputType>::parse(None).is_err());

  let sm = <Utf8BytesMut as InputType>::parse(Some(Value::String("🦀".into()))).unwrap();
  assert_eq!(sm.as_str(), "🦀");
  assert_eq!(<Utf8BytesMut as InputType>::as_raw_value(&sm), Some(&sm));
  assert_eq!(
    <Utf8BytesMut as InputType>::to_value(&sm),
    Value::String("🦀".into())
  );
  assert!(<Utf8BytesMut as InputType>::parse(None).is_err());
}

#[test]
fn empty_and_static_byte_scalars_allocate_nothing() {
  static STATIC_DATA: &[u8] = b"static-graphql-binary-payload-longer-than-thirty-two-bytes!";

  let empty_allocs = allocation_counter::measure(|| {
    let parsed = <Bytes as ScalarType>::parse(Value::Binary(::bytes::Bytes::new())).unwrap();
    assert!(parsed.is_empty());
    let out = <Bytes as ScalarType>::to_value(&parsed);
    assert_eq!(out, Value::Binary(::bytes::Bytes::new()));

    let parsed_mut = <BytesMut as ScalarType>::parse(Value::Binary(::bytes::Bytes::new())).unwrap();
    assert!(parsed_mut.is_empty());
    let out_mut = <BytesMut as ScalarType>::to_value(&parsed_mut);
    assert_eq!(out_mut, Value::Binary(::bytes::Bytes::new()));
  });
  assert_eq!(empty_allocs.count_total, 0);

  let static_allocs = allocation_counter::measure(|| {
    let mut handle = Bytes::from_static(STATIC_DATA);
    handle.advance(7);
    let expected_ptr = STATIC_DATA[7..].as_ptr();
    match <Bytes as ScalarType>::to_value(&handle) {
      Value::Binary(out) => {
        assert_eq!(&out[..], &STATIC_DATA[7..]);
        assert_eq!(out.as_ptr(), expected_ptr);
      }
      other => panic!("expected Value::Binary, got {other:?}"),
    }

    let wide = BytesN::<64>::try_from_static(STATIC_DATA).unwrap();
    match <BytesN<64> as ScalarType>::to_value(&wide) {
      Value::Binary(out) => {
        assert_eq!(&out[..], STATIC_DATA);
        assert_eq!(out.as_ptr(), STATIC_DATA.as_ptr());
      }
      other => panic!("expected Value::Binary, got {other:?}"),
    }
  });
  assert_eq!(static_allocs.count_total, 0);
}

#[cfg(packvec_atomic)]
#[test]
fn shared_byte_and_utf8_scalars_preserve_heap_allocations_zero_copy() {
  // Short `Value::Binary` inputs fitting `INLINE_CAPACITY` are copied inline so they do not
  // allocate an owner block or retain a large backing `bytes::Bytes` buffer.
  for len in [1, Bytes::INLINE_CAPACITY] {
    let source = ::bytes::Bytes::from(vec![0x7bu8; len]);
    let ptr = source.as_ptr();
    let parsed = <Bytes as ScalarType>::parse(Value::Binary(source)).unwrap();
    assert_eq!(parsed.len(), len);
    assert_ne!(
      parsed.as_slice().as_ptr(),
      ptr,
      "len {len} retained heap backing"
    );
    assert!(parsed.is_unique());

    match <Bytes as ScalarType>::to_value(&parsed) {
      Value::Binary(out) => {
        assert_eq!(out.len(), len);
        assert_eq!(&out[..], parsed.as_slice());
      }
      other => panic!("expected Value::Binary, got {other:?}"),
    }
  }

  // A 1-byte slice of a large `bytes::Bytes` releases the large backing buffer immediately on
  // `parse` instead of pinning it for the lifetime of the `Bytes` scalar.
  {
    struct ArcBacking(std::sync::Arc<std::vec::Vec<u8>>);
    impl AsRef<[u8]> for ArcBacking {
      fn as_ref(&self) -> &[u8] {
        self.0.as_slice()
      }
    }

    let backing = std::sync::Arc::new(vec![0xABu8; 64 * 1024]);
    let one_byte =
      ::bytes::Bytes::from_owner(ArcBacking(std::sync::Arc::clone(&backing))).slice(..1);
    assert_eq!(std::sync::Arc::strong_count(&backing), 2);
    let parsed = <Bytes as ScalarType>::parse(Value::Binary(one_byte)).unwrap();
    assert_eq!(std::sync::Arc::strong_count(&backing), 1);
    assert_eq!(parsed.as_slice(), &[0xAB]);
    assert!(parsed.is_unique());
  }

  for len in [Bytes::INLINE_CAPACITY + 1, 1024] {
    let source = ::bytes::Bytes::from(vec![0x7bu8; len]);
    let ptr = source.as_ptr();
    let parsed = <Bytes as ScalarType>::parse(Value::Binary(source)).unwrap();
    assert_eq!(parsed.len(), len);
    assert_eq!(parsed.as_slice().as_ptr(), ptr, "len {len} was copied");

    match <Bytes as ScalarType>::to_value(&parsed) {
      Value::Binary(out) => {
        assert_eq!(out.len(), len);
        assert_eq!(out.as_ptr(), ptr, "to_value copied len {len}");
      }
      other => panic!("expected Value::Binary, got {other:?}"),
    }
  }

  // Zero-inline and wide external-capable budgets also adopt and share zero-copy.
  let src_u0 = ::bytes::Bytes::from(vec![0x42u8; 96]);
  let ptr_u0 = src_u0.as_ptr();
  let parsed_u0 = <BytesN<0> as ScalarType>::parse(Value::Binary(src_u0)).unwrap();
  assert_eq!(parsed_u0.as_slice().as_ptr(), ptr_u0);
  match <BytesN<0> as ScalarType>::to_value(&parsed_u0) {
    Value::Binary(out) => assert_eq!(out.as_ptr(), ptr_u0),
    other => panic!("expected Value::Binary, got {other:?}"),
  }

  let src_wide = ::bytes::Bytes::from(vec![0x24u8; 128]);
  let ptr_wide = src_wide.as_ptr();
  let parsed_wide = <BytesN<64> as ScalarType>::parse(Value::Binary(src_wide)).unwrap();
  assert_eq!(parsed_wide.as_slice().as_ptr(), ptr_wide);
  match <BytesN<64> as ScalarType>::to_value(&parsed_wide) {
    Value::Binary(out) => assert_eq!(out.as_ptr(), ptr_wide),
    other => panic!("expected Value::Binary, got {other:?}"),
  }

  // Two-word budgets cannot adopt a `bytes::Bytes` custom owner, so `parse` falls back to
  // `TWO_WORD_VEC` heap copy and `to_value` shares that heap vector zero-copy.
  let two_payload = vec![0x55u8; BytesN::<TWO_WORDS>::INLINE_CAPACITY + 32];
  let parsed_two = <BytesN<TWO_WORDS> as ScalarType>::parse(binary(&two_payload)).unwrap();
  assert_eq!(parsed_two.as_slice(), two_payload.as_slice());
  let two_ptr = parsed_two.as_slice().as_ptr();
  match <BytesN<TWO_WORDS> as ScalarType>::to_value(&parsed_two) {
    Value::Binary(out) => {
      assert_eq!(&out[..], two_payload.as_slice());
      assert_eq!(out.as_ptr(), two_ptr);
    }
    other => panic!("expected Value::Binary, got {other:?}"),
  }

  let two_utf8 = "é".repeat(Utf8BytesN::<TWO_WORDS>::INLINE_CAPACITY);
  let parsed_two_utf8 =
    <Utf8BytesN<TWO_WORDS> as ScalarType>::parse(Value::String(two_utf8.clone())).unwrap();
  assert_eq!(parsed_two_utf8.as_str(), two_utf8);

  // Inline `Bytes` copies on output without sharing a stack pointer.
  let inline_bytes = Bytes::try_copy_from_slice(b"inline-only").unwrap();
  match <Bytes as ScalarType>::to_value(&inline_bytes) {
    Value::Binary(out) => assert_eq!(&out[..], b"inline-only"),
    other => panic!("expected Value::Binary, got {other:?}"),
  }

  // `Utf8Bytes::parse` copies up to `INLINE_CAPACITY` inline and adopts `String` above it.
  let short_string = "a".repeat(Utf8Bytes::INLINE_CAPACITY);
  let short_ptr = short_string.as_ptr();
  let parsed_short = <Utf8Bytes as ScalarType>::parse(Value::String(short_string)).unwrap();
  assert_eq!(parsed_short.len(), Utf8Bytes::INLINE_CAPACITY);
  assert_ne!(parsed_short.as_str().as_ptr(), short_ptr);

  let long_string = "é🦀".repeat(32);
  let long_ptr = long_string.as_ptr();
  let expected_len = long_string.len();
  let parsed_long = <Utf8Bytes as ScalarType>::parse(Value::String(long_string)).unwrap();
  assert_eq!(parsed_long.len(), expected_len);
  assert_eq!(parsed_long.as_str().as_ptr(), long_ptr);
}

/// A `Value::Binary` that is parsed and output again and again keeps one level: `to_value` takes
/// out the `bytes::Bytes` that `parse` adopted instead of wrapping the handle in a second owner.
#[cfg(packvec_atomic)]
#[test]
fn binary_parsed_and_output_again_and_again_nests_no_owner() {
  fn check<S: packvec::InlineSize>() {
    // Miri interprets every turn, so it runs fewer: one turn is enough to see a level.
    let rounds = if cfg!(miri) { 64 } else { 10_000 };
    let source = ::bytes::Bytes::from((0..=255).collect::<Vec<u8>>());
    let ptr = source.as_ptr();
    // The first turn makes `bytes` promote its vector to the shared form, an allocation that stays.
    let parsed = <packvec::Vec<u8, S> as ScalarType>::parse(Value::Binary(source)).unwrap();
    let mut value = <packvec::Vec<u8, S> as ScalarType>::to_value(&parsed);
    drop(parsed);
    let turns = allocation_counter::measure(|| {
      for _ in 1..rounds {
        let parsed =
          <packvec::Vec<u8, S> as ScalarType>::parse(std::mem::take(&mut value)).unwrap();
        value = <packvec::Vec<u8, S> as ScalarType>::to_value(&parsed);
      }
    });
    // A turn adopts the value in one owner and frees it once the output has taken the value out.
    // A turn that nested would leave the owner live, and the box in which `bytes` wraps the handle.
    assert_eq!(turns.count_current, 0, "{turns:?}");
    match value {
      Value::Binary(out) => {
        assert_eq!(out.as_ptr(), ptr);
        assert_eq!(out, (0..=255).collect::<Vec<u8>>());
        // `bytes`' own handle on the original buffer, held once.
        assert!(out.is_unique());
      }
      other => panic!("expected Value::Binary, got {other:?}"),
    }
  }

  check::<packvec::DefaultSize>();
  check::<<[u8; 0] as packvec::AssocInlineSize>::Size>();
  check::<<[u8; 3 * WORD] as packvec::AssocInlineSize>::Size>();
  check::<<[u8; 64] as packvec::AssocInlineSize>::Size>();
}

#[cfg(any(feature = "std", feature = "alloc"))]
#[test]
fn growable_mutable_scalars_inline_short_inputs_and_adopt_heap_above_capacity() {
  let short_bin = ::bytes::Bytes::from(vec![0x11u8; BytesMut::INLINE_CAPACITY]);
  let short_bin_ptr = short_bin.as_ptr();
  let parsed_short_bin = <BytesMut as ScalarType>::parse(Value::Binary(short_bin)).unwrap();
  assert_eq!(parsed_short_bin.len(), BytesMut::INLINE_CAPACITY);
  assert_ne!(parsed_short_bin.as_slice().as_ptr(), short_bin_ptr);

  let long_payload = vec![0x22u8; 256];
  for parsed in [
    <BytesMut as ScalarType>::parse(binary(&long_payload))
      .unwrap()
      .to_vec(),
    <BytesMutN<0> as ScalarType>::parse(binary(&long_payload))
      .unwrap()
      .to_vec(),
    <BytesMutN<TWO_WORDS> as ScalarType>::parse(binary(&long_payload))
      .unwrap()
      .to_vec(),
    <BytesMutN<64> as ScalarType>::parse(binary(&long_payload))
      .unwrap()
      .to_vec(),
  ] {
    assert_eq!(parsed, long_payload);
  }

  let long_mut = <BytesMut as ScalarType>::parse(binary(&long_payload)).unwrap();
  assert_eq!(
    <BytesMut as ScalarType>::to_value(&long_mut),
    binary(&long_payload)
  );

  let short_str = "b".repeat(Utf8BytesMut::INLINE_CAPACITY);
  let short_str_ptr = short_str.as_ptr();
  let parsed_short_str = <Utf8BytesMut as ScalarType>::parse(Value::String(short_str)).unwrap();
  assert_eq!(parsed_short_str.len(), Utf8BytesMut::INLINE_CAPACITY);
  assert_ne!(parsed_short_str.as_str().as_ptr(), short_str_ptr);

  let long_str = "aé🦀".repeat(40);
  let long_str_ptr = long_str.as_ptr();
  let long_str_expected = long_str.clone();
  let parsed_long_str = <Utf8BytesMut as ScalarType>::parse(Value::String(long_str)).unwrap();
  assert_eq!(parsed_long_str.as_str(), long_str_expected);
  assert_eq!(parsed_long_str.as_str().as_ptr(), long_str_ptr);
  assert_eq!(
    <Utf8BytesMut as ScalarType>::to_value(&parsed_long_str),
    Value::String(long_str_expected.clone())
  );

  let parsed_u0 =
    <Utf8BytesMutN<0> as ScalarType>::parse(Value::String(long_str_expected.clone())).unwrap();
  assert_eq!(parsed_u0.as_str(), long_str_expected);
}

#[test]
fn strict_value_validation_and_bounded_budget_rejection() {
  let bin_val = binary(b"\xff\xfe");
  let utf8_bin_val = binary(b"valid-utf8-in-binary");
  let str_val = Value::String("text".into());
  let num_val = Value::from(42);
  let bool_val = Value::Boolean(true);
  let null_val = Value::Null;
  let list_val = Value::List(vec![Value::from(1)]);

  // Byte scalars accept only `Value::Binary`.
  assert!(<Bytes as ScalarType>::is_valid(&bin_val));
  assert!(<BytesMut as ScalarType>::is_valid(&bin_val));
  for bad in [&str_val, &num_val, &bool_val, &null_val, &list_val] {
    assert!(!<Bytes as ScalarType>::is_valid(bad));
    assert!(!<BytesMut as ScalarType>::is_valid(bad));
    assert!(<Bytes as ScalarType>::parse(bad.clone()).is_err());
    assert!(<BytesMut as ScalarType>::parse(bad.clone()).is_err());
  }

  // UTF-8 scalars accept only `Value::String` (never `Value::Binary`).
  assert!(<Utf8Bytes as ScalarType>::is_valid(&str_val));
  assert!(<Utf8BytesMut as ScalarType>::is_valid(&str_val));
  for bad in [
    &bin_val,
    &utf8_bin_val,
    &num_val,
    &bool_val,
    &null_val,
    &list_val,
  ] {
    assert!(!<Utf8Bytes as ScalarType>::is_valid(bad));
    assert!(!<Utf8BytesMut as ScalarType>::is_valid(bad));
    assert!(<Utf8Bytes as ScalarType>::parse(bad.clone()).is_err());
    assert!(<Utf8BytesMut as ScalarType>::parse(bad.clone()).is_err());
  }

  // Invalid UTF-8 arriving via the binary `Bytes` scalar is rejected by `Utf8Bytes::from_utf8`.
  let raw_invalid = <Bytes as ScalarType>::parse(bin_val).unwrap();
  assert!(Utf8Bytes::from_utf8(raw_invalid).is_err());

  // Bounded 1-word and 2-word budgets accept inline payloads and reject oversized payloads.
  let cap_one = BytesN::<WORD>::INLINE_CAPACITY;
  let fits_one = vec![b'k'; cap_one];
  let over_one = vec![b'k'; cap_one + 1];

  assert_eq!(
    <BytesN<WORD> as ScalarType>::parse(binary(&fits_one))
      .unwrap()
      .as_slice(),
    fits_one.as_slice()
  );
  let err_one = <BytesN<WORD> as ScalarType>::parse(binary(&over_one)).unwrap_err();
  assert!(format!("{err_one:?}").contains("Not enough capacity remaining in buffer"));

  assert_eq!(
    <BytesMutN<WORD> as ScalarType>::parse(binary(&fits_one))
      .unwrap()
      .as_slice(),
    fits_one.as_slice()
  );
  assert!(<BytesMutN<WORD> as ScalarType>::parse(binary(&over_one)).is_err());

  let str_fits = "m".repeat(Utf8BytesN::<WORD>::INLINE_CAPACITY);
  let str_over = "m".repeat(Utf8BytesN::<WORD>::INLINE_CAPACITY + 1);
  assert_eq!(
    <Utf8BytesN<WORD> as ScalarType>::parse(Value::String(str_fits.clone()))
      .unwrap()
      .as_str(),
    str_fits
  );
  assert!(<Utf8BytesN<WORD> as ScalarType>::parse(Value::String(str_over.clone())).is_err());
  assert_eq!(
    <Utf8BytesMutN<WORD> as ScalarType>::parse(Value::String(str_fits.clone()))
      .unwrap()
      .as_str(),
    str_fits
  );
  assert!(<Utf8BytesMutN<WORD> as ScalarType>::parse(Value::String(str_over)).is_err());

  #[cfg(not(packvec_atomic))]
  {
    let cap_two = BytesN::<TWO_WORDS>::INLINE_CAPACITY;
    let over_two = vec![b'q'; cap_two + 1];
    assert!(<BytesN<TWO_WORDS> as ScalarType>::parse(binary(&over_two)).is_err());
    assert!(
      <Utf8BytesN<TWO_WORDS> as ScalarType>::parse(Value::String(
        "m".repeat(Utf8BytesN::<TWO_WORDS>::INLINE_CAPACITY + 1)
      ))
      .is_err()
    );

    let over_default = vec![b'z'; Bytes::INLINE_CAPACITY + 1];
    assert!(<Bytes as ScalarType>::parse(binary(&over_default)).is_err());
    assert!(<BytesN<0> as ScalarType>::parse(binary(b"x")).is_err());

    let over_utf8 = "z".repeat(Utf8Bytes::INLINE_CAPACITY + 1);
    assert!(<Utf8Bytes as ScalarType>::parse(Value::String(over_utf8)).is_err());
    assert!(<Utf8BytesN<0> as ScalarType>::parse(Value::String("x".into())).is_err());
  }

  #[cfg(not(any(feature = "std", feature = "alloc")))]
  {
    let over_mut = vec![b'z'; BytesMut::INLINE_CAPACITY + 1];
    assert!(<BytesMut as ScalarType>::parse(binary(&over_mut)).is_err());
    let over_utf8_mut = "z".repeat(Utf8BytesMut::INLINE_CAPACITY + 1);
    assert!(<Utf8BytesMut as ScalarType>::parse(Value::String(over_utf8_mut)).is_err());
  }
}

struct EchoQuery;

#[Object]
impl EchoQuery {
  async fn bytes(&self, echo: Bytes) -> Bytes {
    echo
  }

  async fn bytes_mut(&self, echo: BytesMut) -> BytesMut {
    echo
  }

  async fn bytes_one_word(&self, echo: BytesN<WORD>) -> BytesN<WORD> {
    echo
  }

  async fn bytes_wide(&self, echo: BytesN<64>) -> BytesN<64> {
    echo
  }

  async fn utf8_bytes(&self, echo: Utf8Bytes) -> Utf8Bytes {
    echo
  }

  async fn utf8_bytes_mut(&self, echo: Utf8BytesMut) -> Utf8BytesMut {
    echo
  }

  async fn utf8_one_word(&self, echo: Utf8BytesN<WORD>) -> Utf8BytesN<WORD> {
    echo
  }

  async fn upstream_bytes(&self) -> ::bytes::Bytes {
    ::bytes::Bytes::from_static(b"upstream")
  }
}

#[test]
fn sdl_declares_bytes_once_never_redeclares_string_and_keeps_claimants_identical() {
  let sdl = Schema::new(EchoQuery, EmptyMutation, EmptySubscription).sdl();
  assert_eq!(sdl.matches("scalar Bytes\n").count(), 1, "{sdl}");
  assert_eq!(sdl.matches("scalar String").count(), 0, "{sdl}");

  struct SharedOnly;
  #[Object(name = "Query")]
  impl SharedOnly {
    async fn value(&self) -> Bytes {
      Bytes::new()
    }
  }

  struct MutOnly;
  #[Object(name = "Query")]
  impl MutOnly {
    async fn value(&self) -> BytesMut {
      BytesMut::new()
    }
  }

  struct BoundedOnly;
  #[Object(name = "Query")]
  impl BoundedOnly {
    async fn value(&self) -> BytesN<WORD> {
      BytesN::<WORD>::new()
    }
  }

  let shared_sdl = Schema::new(SharedOnly, EmptyMutation, EmptySubscription).sdl();
  let mut_sdl = Schema::new(MutOnly, EmptyMutation, EmptySubscription).sdl();
  let bounded_sdl = Schema::new(BoundedOnly, EmptyMutation, EmptySubscription).sdl();
  assert_eq!(shared_sdl, mut_sdl);
  assert_eq!(shared_sdl, bounded_sdl);
}

#[test]
#[cfg_attr(
  miri,
  ignore = "pest stack probing casts a stack pointer to usize under -Zmiri-strict-provenance"
)]
fn schema_executes_queries_with_binary_and_string_variables_and_reports_budget_errors() {
  let schema = Schema::new(EchoQuery, EmptyMutation, EmptySubscription);

  let req = Request::new(
    r#"
      query Echo(
        $b: Bytes!,
        $bm: Bytes!,
        $b1: Bytes!,
        $s: String!,
        $sm: String!,
        $s1: String!
      ) {
        bytes(echo: $b)
        bytesMut(echo: $bm)
        bytesOneWord(echo: $b1)
        utf8Bytes(echo: $s)
        utf8BytesMut(echo: $sm)
        utf8OneWord(echo: $s1)
        upstreamBytes
      }
    "#,
  )
  .variables(Variables::from_value(value!({
    "b": ::bytes::Bytes::from_static(b"alpha"),
    "bm": ::bytes::Bytes::from_static(b"beta"),
    "b1": ::bytes::Bytes::from_static(b"ok"),
    "s": "hello-🦀",
    "sm": "mutable-é",
    "s1": "hi"
  })));

  let resp = block_on(schema.execute(req));
  assert!(
    resp.errors.is_empty(),
    "unexpected errors: {:?}",
    resp.errors
  );
  assert_eq!(
    resp.data,
    value!({
      "bytes": ::bytes::Bytes::from_static(b"alpha"),
      "bytesMut": ::bytes::Bytes::from_static(b"beta"),
      "bytesOneWord": ::bytes::Bytes::from_static(b"ok"),
      "utf8Bytes": "hello-🦀",
      "utf8BytesMut": "mutable-é",
      "utf8OneWord": "hi",
      "upstreamBytes": ::bytes::Bytes::from_static(b"upstream")
    })
  );

  // Oversized variable for a 1-word bounded field surfaces a GraphQL error cleanly.
  let over_req = Request::new(
    r#"
      query Over($b1: Bytes!) {
        bytesOneWord(echo: $b1)
      }
    "#,
  )
  .variables(Variables::from_value(value!({
    "b1": ::bytes::Bytes::from(vec![b'x'; 32])
  })));
  let over_resp = block_on(schema.execute(over_req));
  assert!(!over_resp.errors.is_empty());

  // Wrong wire value type (passing a String variable to a Bytes! input) fails validation.
  let bad_type_req = Request::new(
    r#"
      query Bad($b: Bytes!) {
        bytes(echo: $b)
      }
    "#,
  )
  .variables(Variables::from_value(value!({
    "b": "not-binary"
  })));
  let bad_type_resp = block_on(schema.execute(bad_type_req));
  assert!(!bad_type_resp.errors.is_empty());
}
