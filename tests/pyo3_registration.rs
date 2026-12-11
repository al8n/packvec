//! The classes' canonical module: the first registration that adds all four classes and sets all
//! four `__module__` attributes names it, and a pickle goes through it whatever registers later.
//!
//! The first registration in the process names that module, so this binary holds one test.

#![cfg(all(feature = "pyo3", feature = "std", not(miri)))]

use packvec::{
  python::{PyBytesMut, PySharedBytes, PySharedUtf8Bytes, PyUtf8BytesMut},
  register_classes,
};
use pyo3::{
  prelude::*,
  types::{PyDict, PyList, PyModule},
};

#[test]
fn a_failed_registration_names_nothing_and_later_ones_agree_on_one_module() {
  Python::initialize();
  Python::attach(|py| {
    let namespace = PyDict::new(py);
    let classes = PyList::new(
      py,
      [
        py.get_type::<PySharedBytes>(),
        py.get_type::<PyBytesMut>(),
        py.get_type::<PySharedUtf8Bytes>(),
        py.get_type::<PyUtf8BytesMut>(),
      ],
    )
    .unwrap();
    namespace.set_item("classes", classes).unwrap();
    py.run(
      c"
import sys, types

class Refusing(types.ModuleType):
    # Refuses the third class, once the first two are in.
    def __setattr__(self, name, value):
        if name == 'Utf8Bytes':
            raise RuntimeError('refused')
        super().__setattr__(name, value)

# CPython audits an assignment to a class's `__module__`, and a hook that raises refuses it. This
# one refuses the third class's while `refuse_module` is set, once the first two have theirs.
refuse_module = True
def audit(event, args):
    if (refuse_module and event == 'object.__setattr__' and args[1] == '__module__'
            and args[0].__name__ == 'Utf8Bytes'):
        raise RuntimeError('refused __module__')
sys.addaudithook(audit)

before = [cls.__module__ for cls in classes]
refused = types.ModuleType('packvec_registration_refused')
refusing = Refusing('packvec_registration_refusing')
first = types.ModuleType('packvec_registration_first')
second = types.ModuleType('packvec_registration_second')
",
      Some(&namespace),
      Some(&namespace),
    )
    .unwrap();
    let module = |name: &str| {
      namespace
        .get_item(name)
        .unwrap()
        .unwrap()
        .cast_into::<PyModule>()
        .unwrap()
    };

    // CPython refuses one class's `__module__`: the registration names nothing, and the classes
    // set before it take back the modules they had.
    let refused = register_classes(&module("refused"), "packvec_registration_refused").unwrap_err();
    assert!(refused.to_string().contains("refused __module__"));
    py.run(
      c"
assert [cls.__module__ for cls in classes] == before
refuse_module = False
",
      Some(&namespace),
      Some(&namespace),
    )
    .unwrap();

    assert!(register_classes(&module("refusing"), "packvec_registration_refusing").is_err());
    register_classes(&module("first"), "packvec_registration_first").unwrap();
    register_classes(&module("second"), "packvec_registration_second").unwrap();

    // Only the first module is importable: instances made through the second unpickle through it.
    py.run(
      c"
import pickle
sys.modules['packvec_registration_first'] = first
assert [cls.__module__ for cls in classes] == ['packvec_registration_first'] * 4
assert classes == [first.Bytes, first.BytesMut, first.Utf8Bytes, first.Utf8BytesMut]
values = [
    second.Bytes.from_bytes(b'abc'),
    second.BytesMut.from_bytes(b'def'),
    second.Utf8Bytes.from_str('ghi'),
    second.Utf8BytesMut.from_str('jkl'),
]
for value in values:
    restored = pickle.loads(pickle.dumps(value))
    assert type(restored) is type(value)
    assert bytes(restored) == bytes(value)
",
      Some(&namespace),
      Some(&namespace),
    )
    .unwrap();
  });
}
