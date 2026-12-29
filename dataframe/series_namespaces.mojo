"""Namespaces of `Series`: the `Expr` namespaces over one series.

Each method builds the matching expression on the series' column and
evaluates it with `Series.apply`, so no kernel is written twice. Methods
that take another expression take an `Expr` written against this series'
name."""

from std.collections import Optional
from dataframe.dtype import DataType
from dataframe.expr import Expr, _no_default, col
from dataframe.series import Series
from dataframe.frame import DataFrame


@fieldwise_init
struct SeriesStr(Copyable):
    """Text operations: the `Expr.str()` methods over this series."""

    var _series: Series

    def len_chars(self) raises -> Series:
        """See `Expr.str().len_chars`."""
        return self._series.apply(col(self._series.name()).str().len_chars())

    def len_bytes(self) raises -> Series:
        """See `Expr.str().len_bytes`."""
        return self._series.apply(col(self._series.name()).str().len_bytes())

    def to_uppercase(self) raises -> Series:
        """See `Expr.str().to_uppercase`."""
        return self._series.apply(col(self._series.name()).str().to_uppercase())

    def to_lowercase(self) raises -> Series:
        """See `Expr.str().to_lowercase`."""
        return self._series.apply(col(self._series.name()).str().to_lowercase())

    def strip_chars(self, characters: String = "") raises -> Series:
        """See `Expr.str().strip_chars`."""
        return self._series.apply(
            col(self._series.name()).str().strip_chars(characters)
        )

    def strip_chars_start(self, characters: String = "") raises -> Series:
        """See `Expr.str().strip_chars_start`."""
        return self._series.apply(
            col(self._series.name()).str().strip_chars_start(characters)
        )

    def strip_chars_end(self, characters: String = "") raises -> Series:
        """See `Expr.str().strip_chars_end`."""
        return self._series.apply(
            col(self._series.name()).str().strip_chars_end(characters)
        )

    def starts_with(self, prefix: String) raises -> Series:
        """See `Expr.str().starts_with`."""
        return self._series.apply(
            col(self._series.name()).str().starts_with(prefix)
        )

    def ends_with(self, suffix: String) raises -> Series:
        """See `Expr.str().ends_with`."""
        return self._series.apply(
            col(self._series.name()).str().ends_with(suffix)
        )

    def contains(
        self,
        pattern: String,
        literal: Bool = False,
        strict: Bool = True,
    ) raises -> Series:
        """See `Expr.str().contains`."""
        return self._series.apply(
            col(self._series.name()).str().contains(pattern, literal, strict)
        )

    def _paired(self, other: Series, expr: Expr) raises -> Series:
        """Evaluate `expr`, written over this series' name and `__right`,
        with `other` as `__right`: rows pair by position."""
        if len(self._series) != len(other):
            raise Error(
                "Series lengths differ: "
                + String(len(self._series))
                + " and "
                + String(len(other))
            )
        var frame = DataFrame([self._series.copy(), other.rename("__right")])
        var name = self._series.name()
        return frame._select_exprs([expr.alias(name)]).column(name)

    def starts_with(self, prefix: Expr) raises -> Series:
        """See `Expr.str().starts_with(Expr)`; `prefix` is written against
        this series' name."""
        return self._series.apply(
            col(self._series.name()).str().starts_with(prefix)
        )

    def starts_with(self, prefix: Series) raises -> Series:
        """Whether each string starts with `prefix`'s string at the same
        position; see `Expr.str().starts_with(Expr)`."""
        return self._paired(
            prefix, col(self._series.name()).str().starts_with(col("__right"))
        )

    def ends_with(self, suffix: Expr) raises -> Series:
        """See `Expr.str().ends_with(Expr)`."""
        return self._series.apply(
            col(self._series.name()).str().ends_with(suffix)
        )

    def ends_with(self, suffix: Series) raises -> Series:
        """Whether each string ends with `suffix`'s string at the same
        position; see `Expr.str().ends_with(Expr)`."""
        return self._paired(
            suffix, col(self._series.name()).str().ends_with(col("__right"))
        )

    def contains(
        self,
        pattern: Expr,
        literal: Bool = False,
        strict: Bool = True,
    ) raises -> Series:
        """See `Expr.str().contains(Expr)`."""
        return self._series.apply(
            col(self._series.name()).str().contains(pattern, literal, strict)
        )

    def contains(
        self,
        pattern: Series,
        literal: Bool = False,
        strict: Bool = True,
    ) raises -> Series:
        """Whether each string matches `pattern`'s string at the same
        position; see `Expr.str().contains(Expr)`."""
        return self._paired(
            pattern,
            col(self._series.name())
            .str()
            .contains(col("__right"), literal, strict),
        )

    def extract(self, pattern: String, group_index: Int = 1) raises -> Series:
        """See `Expr.str().extract`."""
        return self._series.apply(
            col(self._series.name()).str().extract(pattern, group_index)
        )

    def extract_groups(self, pattern: String) raises -> Series:
        """See `Expr.str().extract_groups`."""
        return self._series.apply(
            col(self._series.name()).str().extract_groups(pattern)
        )

    def escape_regex(self) raises -> Series:
        """See `Expr.str().escape_regex`."""
        return self._series.apply(col(self._series.name()).str().escape_regex())

    def extract_all(self, pattern: String) raises -> Series:
        """See `Expr.str().extract_all`."""
        return self._series.apply(
            col(self._series.name()).str().extract_all(pattern)
        )

    def like(self, pattern: String) raises -> Series:
        """See `Expr.str().like`."""
        return self._series.apply(col(self._series.name()).str().like(pattern))

    def replace(
        self,
        pattern: String,
        value: String,
        literal: Bool = False,
        n: Int = 1,
    ) raises -> Series:
        """See `Expr.str().replace`."""
        return self._series.apply(
            col(self._series.name()).str().replace(pattern, value, literal, n)
        )

    def replace_all(
        self,
        pattern: String,
        value: String,
        literal: Bool = False,
    ) raises -> Series:
        """See `Expr.str().replace_all`."""
        return self._series.apply(
            col(self._series.name()).str().replace_all(pattern, value, literal)
        )

    def replace(
        self,
        pattern: String,
        value: Expr,
        literal: Bool = False,
        n: Int = 1,
    ) raises -> Series:
        """See `Expr.str().replace(String, Expr)`."""
        return self._series.apply(
            col(self._series.name()).str().replace(pattern, value, literal, n)
        )

    def replace(
        self,
        pattern: String,
        value: Series,
        literal: Bool = False,
        n: Int = 1,
    ) raises -> Series:
        """Replace the first `n` matches with `value`'s string at the same
        position; see `Expr.str().replace(String, Expr)`."""
        return self._paired(
            value,
            col(self._series.name())
            .str()
            .replace(pattern, col("__right"), literal, n),
        )

    def replace_all(
        self,
        pattern: String,
        value: Expr,
        literal: Bool = False,
    ) raises -> Series:
        """See `Expr.str().replace_all(String, Expr)`."""
        return self._series.apply(
            col(self._series.name()).str().replace_all(pattern, value, literal)
        )

    def replace_all(
        self,
        pattern: String,
        value: Series,
        literal: Bool = False,
    ) raises -> Series:
        """Replace every match with `value`'s string at the same position;
        see `Expr.str().replace_all(String, Expr)`."""
        return self._paired(
            value,
            col(self._series.name())
            .str()
            .replace_all(pattern, col("__right"), literal),
        )

    def slice(self, offset: Int, length: Int = -1) raises -> Series:
        """See `Expr.str().slice`."""
        return self._series.apply(
            col(self._series.name()).str().slice(offset, length)
        )

    def head(self, n: Int = 5) raises -> Series:
        """See `Expr.str().head`."""
        return self._series.apply(col(self._series.name()).str().head(n))

    def tail(self, n: Int = 5) raises -> Series:
        """See `Expr.str().tail`."""
        return self._series.apply(col(self._series.name()).str().tail(n))

    def reverse(self) raises -> Series:
        """See `Expr.str().reverse`."""
        return self._series.apply(col(self._series.name()).str().reverse())

    def pad_start(self, length: Int, fill_char: String = " ") raises -> Series:
        """See `Expr.str().pad_start`."""
        return self._series.apply(
            col(self._series.name()).str().pad_start(length, fill_char)
        )

    def pad_end(self, length: Int, fill_char: String = " ") raises -> Series:
        """See `Expr.str().pad_end`."""
        return self._series.apply(
            col(self._series.name()).str().pad_end(length, fill_char)
        )

    def strptime(
        self,
        dtype: DataType,
        format: String = "",
        strict: Bool = True,
    ) raises -> Series:
        """See `Expr.str().strptime`."""
        return self.strptime(dtype.name(), format, strict)

    def strptime(
        self,
        dtype: String,
        format: String = "",
        strict: Bool = True,
    ) raises -> Series:
        """See `Expr.str().strptime`."""
        return self._series.apply(
            col(self._series.name()).str().strptime(dtype, format, strict)
        )

    def to_date(self, format: String = "") raises -> Series:
        """See `Expr.str().to_date`."""
        return self._series.apply(
            col(self._series.name()).str().to_date(format)
        )

    def to_time(self, format: String = "") raises -> Series:
        """See `Expr.str().to_time`."""
        return self._series.apply(
            col(self._series.name()).str().to_time(format)
        )

    def to_datetime(
        self,
        format: String = "",
        unit: String = "us",
        time_zone: String = "",
    ) raises -> Series:
        """See `Expr.str().to_datetime`."""
        return self._series.apply(
            col(self._series.name()).str().to_datetime(format, unit, time_zone)
        )

    def zfill(self, width: Int) raises -> Series:
        """See `Expr.str().zfill`."""
        return self._series.apply(col(self._series.name()).str().zfill(width))

    def split(
        self,
        by: String,
        inclusive: Bool = False,
        literal: Bool = True,
        strict: Bool = True,
    ) raises -> Series:
        """See `Expr.str().split`."""
        return self._series.apply(
            col(self._series.name()).str().split(by, inclusive, literal, strict)
        )

    def split_exact(
        self,
        by: String,
        n: Int,
        inclusive: Bool = False,
    ) raises -> Series:
        """See `Expr.str().split_exact`."""
        return self._series.apply(
            col(self._series.name()).str().split_exact(by, n, inclusive)
        )

    def splitn(self, by: String, n: Int) raises -> Series:
        """See `Expr.str().splitn`."""
        return self._series.apply(col(self._series.name()).str().splitn(by, n))

    def to_titlecase(self) raises -> Series:
        """See `Expr.str().to_titlecase`."""
        return self._series.apply(col(self._series.name()).str().to_titlecase())

    def strip_prefix(self, prefix: String) raises -> Series:
        """See `Expr.str().strip_prefix`."""
        return self._series.apply(
            col(self._series.name()).str().strip_prefix(prefix)
        )

    def strip_suffix(self, suffix: String) raises -> Series:
        """See `Expr.str().strip_suffix`."""
        return self._series.apply(
            col(self._series.name()).str().strip_suffix(suffix)
        )

    def find(self, pattern: String, literal: Bool = False) raises -> Series:
        """See `Expr.str().find`."""
        return self._series.apply(
            col(self._series.name()).str().find(pattern, literal)
        )

    def count_matches(
        self,
        pattern: String,
        literal: Bool = False,
    ) raises -> Series:
        """See `Expr.str().count_matches`."""
        return self._series.apply(
            col(self._series.name()).str().count_matches(pattern, literal)
        )

    def contains_any(
        self,
        patterns: List[String],
        ascii_case_insensitive: Bool = False,
    ) raises -> Series:
        """See `Expr.str().contains_any`."""
        return self._series.apply(
            col(self._series.name())
            .str()
            .contains_any(patterns, ascii_case_insensitive)
        )

    def replace_many(
        self,
        patterns: List[String],
        replace_with: List[String],
        ascii_case_insensitive: Bool = False,
        leftmost: Bool = False,
    ) raises -> Series:
        """See `Expr.str().replace_many`."""
        return self._series.apply(
            col(self._series.name())
            .str()
            .replace_many(
                patterns, replace_with, ascii_case_insensitive, leftmost
            )
        )

    def replace_many(
        self,
        patterns: List[String],
        replace_with: String,
        ascii_case_insensitive: Bool = False,
        leftmost: Bool = False,
    ) raises -> Series:
        """See `Expr.str().replace_many`."""
        return self._series.apply(
            col(self._series.name())
            .str()
            .replace_many(
                patterns, replace_with, ascii_case_insensitive, leftmost
            )
        )

    def encode(self, encoding: String) raises -> Series:
        """See `Expr.str().encode`."""
        return self._series.apply(
            col(self._series.name()).str().encode(encoding)
        )

    def decode(self, encoding: String, strict: Bool = True) raises -> Series:
        """See `Expr.str().decode`."""
        return self._series.apply(
            col(self._series.name()).str().decode(encoding, strict)
        )

    def json_path_match(self, path: String) raises -> Series:
        """See `Expr.str().json_path_match`."""
        return self._series.apply(
            col(self._series.name()).str().json_path_match(path)
        )

    def json_decode(self, dtype: DataType) raises -> Series:
        """See `Expr.str().json_decode`."""
        return self._series.apply(
            col(self._series.name()).str().json_decode(dtype)
        )

    def normalize(self, form: String = "NFC") raises -> Series:
        """See `Expr.str().normalize`."""
        return self._series.apply(
            col(self._series.name()).str().normalize(form)
        )

    def to_integer(self, base: Int = 10, strict: Bool = True) raises -> Series:
        """See `Expr.str().to_integer`."""
        return self._series.apply(
            col(self._series.name()).str().to_integer(base, strict)
        )

    def to_decimal(self, *, scale: Int) raises -> Series:
        """See `Expr.str().to_decimal`."""
        return self._series.apply(
            col(self._series.name()).str().to_decimal(scale=scale)
        )

    def join(
        self,
        delimiter: String = "",
        ignore_nulls: Bool = True,
    ) raises -> Series:
        """See `Expr.str().join`."""
        return self._series.apply(
            col(self._series.name()).str().join(delimiter, ignore_nulls)
        )


@fieldwise_init
struct SeriesDt(Copyable):
    """Temporal operations: the `Expr.dt()` methods over this series."""

    var _series: Series

    def quarter(self) raises -> Series:
        """See `Expr.dt().quarter`."""
        return self._series.apply(col(self._series.name()).dt().quarter())

    def week(self) raises -> Series:
        """See `Expr.dt().week`."""
        return self._series.apply(col(self._series.name()).dt().week())

    def iso_year(self) raises -> Series:
        """See `Expr.dt().iso_year`."""
        return self._series.apply(col(self._series.name()).dt().iso_year())

    def millisecond(self) raises -> Series:
        """See `Expr.dt().millisecond`."""
        return self._series.apply(col(self._series.name()).dt().millisecond())

    def microsecond(self) raises -> Series:
        """See `Expr.dt().microsecond`."""
        return self._series.apply(col(self._series.name()).dt().microsecond())

    def century(self) raises -> Series:
        """See `Expr.dt().century`."""
        return self._series.apply(col(self._series.name()).dt().century())

    def millennium(self) raises -> Series:
        """See `Expr.dt().millennium`."""
        return self._series.apply(col(self._series.name()).dt().millennium())

    def month_start(self) raises -> Series:
        """See `Expr.dt().month_start`."""
        return self._series.apply(col(self._series.name()).dt().month_start())

    def month_end(self) raises -> Series:
        """See `Expr.dt().month_end`."""
        return self._series.apply(col(self._series.name()).dt().month_end())

    def days_in_month(self) raises -> Series:
        """See `Expr.dt().days_in_month`."""
        return self._series.apply(col(self._series.name()).dt().days_in_month())

    def is_leap_year(self) raises -> Series:
        """See `Expr.dt().is_leap_year`."""
        return self._series.apply(col(self._series.name()).dt().is_leap_year())

    def epoch(self, time_unit: String = "us") raises -> Series:
        """See `Expr.dt().epoch`."""
        return self._series.apply(
            col(self._series.name()).dt().epoch(time_unit)
        )

    def timestamp(self, time_unit: String = "us") raises -> Series:
        """See `Expr.dt().timestamp`."""
        return self._series.apply(
            col(self._series.name()).dt().timestamp(time_unit)
        )

    def round(self, every: String) raises -> Series:
        """See `Expr.dt().round`."""
        return self._series.apply(col(self._series.name()).dt().round(every))

    def with_time_unit(self, time_unit: String) raises -> Series:
        """See `Expr.dt().with_time_unit`."""
        return self._series.apply(
            col(self._series.name()).dt().with_time_unit(time_unit)
        )

    def combine(self, time: Expr, time_unit: String = "us") raises -> Series:
        """See `Expr.dt().combine`."""
        return self._series.apply(
            col(self._series.name()).dt().combine(time, time_unit)
        )

    def replace(
        self,
        year: Expr = _no_default(),
        month: Expr = _no_default(),
        day: Expr = _no_default(),
        hour: Expr = _no_default(),
        minute: Expr = _no_default(),
        second: Expr = _no_default(),
        microsecond: Expr = _no_default(),
        ambiguous: String = "raise",
    ) raises -> Series:
        """See `Expr.dt().replace`."""
        return self._series.apply(
            col(self._series.name())
            .dt()
            .replace(
                year, month, day, hour, minute, second, microsecond, ambiguous
            )
        )

    def is_business_day(
        self,
        week_mask: List[Bool] = [True, True, True, True, True, False, False],
        holidays: List[String] = List[String](),
    ) raises -> Series:
        """See `Expr.dt().is_business_day`."""
        return self._series.apply(
            col(self._series.name()).dt().is_business_day(week_mask, holidays)
        )

    def add_business_days(
        self,
        n: Expr,
        week_mask: List[Bool] = [True, True, True, True, True, False, False],
        holidays: List[String] = List[String](),
        roll: String = "raise",
    ) raises -> Series:
        """See `Expr.dt().add_business_days`."""
        return self._series.apply(
            col(self._series.name())
            .dt()
            .add_business_days(n, week_mask, holidays, roll)
        )

    def year(self) raises -> Series:
        """See `Expr.dt().year`."""
        return self._series.apply(col(self._series.name()).dt().year())

    def month(self) raises -> Series:
        """See `Expr.dt().month`."""
        return self._series.apply(col(self._series.name()).dt().month())

    def day(self) raises -> Series:
        """See `Expr.dt().day`."""
        return self._series.apply(col(self._series.name()).dt().day())

    def hour(self) raises -> Series:
        """See `Expr.dt().hour`."""
        return self._series.apply(col(self._series.name()).dt().hour())

    def minute(self) raises -> Series:
        """See `Expr.dt().minute`."""
        return self._series.apply(col(self._series.name()).dt().minute())

    def second(self) raises -> Series:
        """See `Expr.dt().second`."""
        return self._series.apply(col(self._series.name()).dt().second())

    def nanosecond(self) raises -> Series:
        """See `Expr.dt().nanosecond`."""
        return self._series.apply(col(self._series.name()).dt().nanosecond())

    def weekday(self) raises -> Series:
        """See `Expr.dt().weekday`."""
        return self._series.apply(col(self._series.name()).dt().weekday())

    def ordinal_day(self) raises -> Series:
        """See `Expr.dt().ordinal_day`."""
        return self._series.apply(col(self._series.name()).dt().ordinal_day())

    def date(self) raises -> Series:
        """See `Expr.dt().date`."""
        return self._series.apply(col(self._series.name()).dt().date())

    def time(self) raises -> Series:
        """See `Expr.dt().time`."""
        return self._series.apply(col(self._series.name()).dt().time())

    def truncate(self, every: String) raises -> Series:
        """See `Expr.dt().truncate`."""
        return self._series.apply(col(self._series.name()).dt().truncate(every))

    def offset_by(self, by: String) raises -> Series:
        """See `Expr.dt().offset_by`."""
        return self._series.apply(col(self._series.name()).dt().offset_by(by))

    def total(self, unit: String) raises -> Series:
        """See `Expr.dt().total`."""
        return self._series.apply(col(self._series.name()).dt().total(unit))

    def total_days(self) raises -> Series:
        """See `Expr.dt().total_days`."""
        return self._series.apply(col(self._series.name()).dt().total_days())

    def total_hours(self) raises -> Series:
        """See `Expr.dt().total_hours`."""
        return self._series.apply(col(self._series.name()).dt().total_hours())

    def total_minutes(self) raises -> Series:
        """See `Expr.dt().total_minutes`."""
        return self._series.apply(col(self._series.name()).dt().total_minutes())

    def total_seconds(self) raises -> Series:
        """See `Expr.dt().total_seconds`."""
        return self._series.apply(col(self._series.name()).dt().total_seconds())

    def total_milliseconds(self) raises -> Series:
        """See `Expr.dt().total_milliseconds`."""
        return self._series.apply(
            col(self._series.name()).dt().total_milliseconds()
        )

    def total_microseconds(self) raises -> Series:
        """See `Expr.dt().total_microseconds`."""
        return self._series.apply(
            col(self._series.name()).dt().total_microseconds()
        )

    def total_nanoseconds(self) raises -> Series:
        """See `Expr.dt().total_nanoseconds`."""
        return self._series.apply(
            col(self._series.name()).dt().total_nanoseconds()
        )

    def strftime(self, format: String) raises -> Series:
        """See `Expr.dt().strftime`."""
        return self._series.apply(
            col(self._series.name()).dt().strftime(format)
        )

    def to_string(self, format: String) raises -> Series:
        """See `Expr.dt().to_string`."""
        return self._series.apply(
            col(self._series.name()).dt().to_string(format)
        )

    def replace_time_zone(
        self,
        time_zone: String,
        ambiguous: String = "raise",
        non_existent: String = "raise",
    ) raises -> Series:
        """See `Expr.dt().replace_time_zone`."""
        return self._series.apply(
            col(self._series.name())
            .dt()
            .replace_time_zone(time_zone, ambiguous, non_existent)
        )

    def convert_time_zone(self, time_zone: String) raises -> Series:
        """See `Expr.dt().convert_time_zone`."""
        return self._series.apply(
            col(self._series.name()).dt().convert_time_zone(time_zone)
        )


@fieldwise_init
struct SeriesList(Copyable):
    """List operations: the `Expr.list()` methods over this series."""

    var _series: Series

    def len(self) raises -> Series:
        """See `Expr.list().len`."""
        return self._series.apply(col(self._series.name()).list().len())

    def get(self, index: Int) raises -> Series:
        """See `Expr.list().get`."""
        return self._series.apply(col(self._series.name()).list().get(index))

    def item(self, *, allow_empty: Bool = False) raises -> Series:
        """See `Expr.list().item`."""
        return self._series.apply(
            col(self._series.name()).list().item(allow_empty=allow_empty)
        )

    def sample(
        self,
        n: Optional[Int] = None,
        *,
        fraction: Optional[Float64] = None,
        with_replacement: Bool = False,
        shuffle: Bool = False,
        seed: Optional[Int] = None,
    ) raises -> Series:
        """See `Expr.list().sample`."""
        return self._series.apply(
            col(self._series.name())
            .list()
            .sample(
                n,
                fraction=fraction,
                with_replacement=with_replacement,
                shuffle=shuffle,
                seed=seed,
            )
        )

    def first(self) raises -> Series:
        """See `Expr.list().first`."""
        return self._series.apply(col(self._series.name()).list().first())

    def last(self) raises -> Series:
        """See `Expr.list().last`."""
        return self._series.apply(col(self._series.name()).list().last())

    def contains(self, value: String) raises -> Series:
        """See `Expr.list().contains`."""
        return self._series.apply(
            col(self._series.name()).list().contains(value)
        )

    def contains(self, item: Expr) raises -> Series:
        """See `Expr.list().contains`."""
        return self._series.apply(
            col(self._series.name()).list().contains(item)
        )

    def contains(self, value: Bool) raises -> Series:
        """See `Expr.list().contains`."""
        return self._series.apply(
            col(self._series.name()).list().contains(value)
        )

    def contains(self, value: Int) raises -> Series:
        """See `Expr.list().contains`."""
        return self._series.apply(
            col(self._series.name()).list().contains(value)
        )

    def contains(self, value: Int64) raises -> Series:
        """See `Expr.list().contains`."""
        return self._series.apply(
            col(self._series.name()).list().contains(value)
        )

    def contains(self, value: Float64) raises -> Series:
        """See `Expr.list().contains`."""
        return self._series.apply(
            col(self._series.name()).list().contains(value)
        )

    def join(
        self,
        separator: String,
        ignore_nulls: Bool = True,
    ) raises -> Series:
        """See `Expr.list().join`."""
        return self._series.apply(
            col(self._series.name()).list().join(separator, ignore_nulls)
        )

    def sum(self) raises -> Series:
        """See `Expr.list().sum`."""
        return self._series.apply(col(self._series.name()).list().sum())

    def min(self) raises -> Series:
        """See `Expr.list().min`."""
        return self._series.apply(col(self._series.name()).list().min())

    def max(self) raises -> Series:
        """See `Expr.list().max`."""
        return self._series.apply(col(self._series.name()).list().max())

    def mean(self) raises -> Series:
        """See `Expr.list().mean`."""
        return self._series.apply(col(self._series.name()).list().mean())

    def median(self) raises -> Series:
        """See `Expr.list().median`."""
        return self._series.apply(col(self._series.name()).list().median())

    def std(self, ddof: Int = 1) raises -> Series:
        """See `Expr.list().std`."""
        return self._series.apply(col(self._series.name()).list().std(ddof))

    def var(self, ddof: Int = 1) raises -> Series:
        """See `Expr.list().var`."""
        return self._series.apply(col(self._series.name()).list().var(ddof))

    def any(self) raises -> Series:
        """See `Expr.list().any`."""
        return self._series.apply(col(self._series.name()).list().any())

    def all(self) raises -> Series:
        """See `Expr.list().all`."""
        return self._series.apply(col(self._series.name()).list().all())

    def arg_min(self) raises -> Series:
        """See `Expr.list().arg_min`."""
        return self._series.apply(col(self._series.name()).list().arg_min())

    def arg_max(self) raises -> Series:
        """See `Expr.list().arg_max`."""
        return self._series.apply(col(self._series.name()).list().arg_max())

    def count_matches(self, item: Expr) raises -> Series:
        """See `Expr.list().count_matches`."""
        return self._series.apply(
            col(self._series.name()).list().count_matches(item)
        )

    def count_matches(self, value: String) raises -> Series:
        """See `Expr.list().count_matches`."""
        return self._series.apply(
            col(self._series.name()).list().count_matches(value)
        )

    def eval(self, expr: Expr) raises -> Series:
        """See `Expr.list().eval`."""
        return self._series.apply(col(self._series.name()).list().eval(expr))

    def filter(self, predicate: Expr) raises -> Series:
        """See `Expr.list().filter`."""
        return self._series.apply(
            col(self._series.name()).list().filter(predicate)
        )

    def agg(self, expr: Expr) raises -> Series:
        """See `Expr.list().agg`."""
        return self._series.apply(col(self._series.name()).list().agg(expr))

    def to_struct(self, fields: List[String]) raises -> Series:
        """See `Expr.list().to_struct`."""
        return self._series.apply(
            col(self._series.name()).list().to_struct(fields)
        )

    def to_array(self, width: Int) raises -> Series:
        """See `Expr.list().to_array`."""
        return self._series.apply(
            col(self._series.name()).list().to_array(width)
        )

    def explode(
        self,
        *,
        empty_as_null: Bool = False,
        keep_nulls: Bool = True,
    ) raises -> Series:
        """See `Expr.list().explode`."""
        return self._series.apply(
            col(self._series.name())
            .list()
            .explode(empty_as_null=empty_as_null, keep_nulls=keep_nulls)
        )

    def set_union(self, other: Expr) raises -> Series:
        """See `Expr.list().set_union`."""
        return self._series.apply(
            col(self._series.name()).list().set_union(other)
        )

    def set_intersection(self, other: Expr) raises -> Series:
        """See `Expr.list().set_intersection`."""
        return self._series.apply(
            col(self._series.name()).list().set_intersection(other)
        )

    def set_difference(self, other: Expr) raises -> Series:
        """See `Expr.list().set_difference`."""
        return self._series.apply(
            col(self._series.name()).list().set_difference(other)
        )

    def set_symmetric_difference(self, other: Expr) raises -> Series:
        """See `Expr.list().set_symmetric_difference`."""
        return self._series.apply(
            col(self._series.name()).list().set_symmetric_difference(other)
        )

    def unique(self, maintain_order: Bool = False) raises -> Series:
        """See `Expr.list().unique`."""
        return self._series.apply(
            col(self._series.name()).list().unique(maintain_order)
        )

    def n_unique(self) raises -> Series:
        """See `Expr.list().n_unique`."""
        return self._series.apply(col(self._series.name()).list().n_unique())

    def sort(
        self,
        descending: Bool = False,
        nulls_last: Bool = False,
    ) raises -> Series:
        """See `Expr.list().sort`."""
        return self._series.apply(
            col(self._series.name()).list().sort(descending, nulls_last)
        )

    def reverse(self) raises -> Series:
        """See `Expr.list().reverse`."""
        return self._series.apply(col(self._series.name()).list().reverse())

    def slice(self, offset: Int, length: Int = -1) raises -> Series:
        """See `Expr.list().slice`."""
        return self._series.apply(
            col(self._series.name()).list().slice(offset, length)
        )

    def head(self, n: Int = 5) raises -> Series:
        """See `Expr.list().head`."""
        return self._series.apply(col(self._series.name()).list().head(n))

    def tail(self, n: Int = 5) raises -> Series:
        """See `Expr.list().tail`."""
        return self._series.apply(col(self._series.name()).list().tail(n))

    def gather(
        self,
        indices: List[Int],
        null_on_oob: Bool = False,
    ) raises -> Series:
        """See `Expr.list().gather`."""
        return self._series.apply(
            col(self._series.name()).list().gather(indices, null_on_oob)
        )

    def gather_every(self, n: Int, offset: Int = 0) raises -> Series:
        """See `Expr.list().gather_every`."""
        return self._series.apply(
            col(self._series.name()).list().gather_every(n, offset)
        )

    def drop_nulls(self) raises -> Series:
        """See `Expr.list().drop_nulls`."""
        return self._series.apply(col(self._series.name()).list().drop_nulls())

    def shift(self, n: Int = 1) raises -> Series:
        """See `Expr.list().shift`."""
        return self._series.apply(col(self._series.name()).list().shift(n))

    def diff(self, n: Int = 1) raises -> Series:
        """See `Expr.list().diff`."""
        return self._series.apply(col(self._series.name()).list().diff(n))

    def concat(self, other: Expr) raises -> Series:
        """See `Expr.list().concat`."""
        return self._series.apply(col(self._series.name()).list().concat(other))

    def concat(self, other: List[Expr]) raises -> Series:
        """See `Expr.list().concat`."""
        return self._series.apply(col(self._series.name()).list().concat(other))


@fieldwise_init
struct SeriesCat(Copyable):
    """Categorical operations: the `Expr.cat()` methods over this series."""

    var _series: Series

    def get_categories(self) raises -> Series:
        """See `Expr.cat().get_categories`."""
        return self._series.apply(
            col(self._series.name()).cat().get_categories()
        )

    def physical(self) raises -> Series:
        """See `Expr.cat().physical`."""
        return self._series.apply(col(self._series.name()).cat().physical())

    def len_bytes(self) raises -> Series:
        """See `Expr.cat().len_bytes`."""
        return self._series.apply(col(self._series.name()).cat().len_bytes())

    def len_chars(self) raises -> Series:
        """See `Expr.cat().len_chars`."""
        return self._series.apply(col(self._series.name()).cat().len_chars())

    def starts_with(self, prefix: String) raises -> Series:
        """See `Expr.cat().starts_with`."""
        return self._series.apply(
            col(self._series.name()).cat().starts_with(prefix)
        )

    def ends_with(self, suffix: String) raises -> Series:
        """See `Expr.cat().ends_with`."""
        return self._series.apply(
            col(self._series.name()).cat().ends_with(suffix)
        )

    def slice(self, offset: Int, length: Int = -1) raises -> Series:
        """See `Expr.cat().slice`."""
        return self._series.apply(
            col(self._series.name()).cat().slice(offset, length)
        )


@fieldwise_init
struct SeriesStruct(Copyable):
    """Struct operations: the `Expr.struct()` methods over this series."""

    var _series: Series

    def field(self, name: String) raises -> Series:
        """See `Expr.struct().field`; the result is named after the field."""
        return (
            self._series._frame()
            ._select_exprs([col(self._series.name()).struct().field(name)])
            .column(name)
        )

    def rename_fields(self, names: List[String]) raises -> Series:
        """See `Expr.struct().rename_fields`."""
        return self._series.apply(
            col(self._series.name()).struct().rename_fields(names)
        )

    def with_fields(self, fields: List[Expr]) raises -> Series:
        """See `Expr.struct().with_fields`; other expressions in `fields`
        can read only this series."""
        return self._series.apply(
            col(self._series.name()).struct().with_fields(fields)
        )

    def unnest(self) raises -> DataFrame:
        """Every field as a column of a frame, null where the struct is."""
        return self._series._frame().select_exprs(
            [col(self._series.name()).struct().unnest()]
        )

    def json_encode(self) raises -> Series:
        """See `Expr.struct().json_encode`."""
        return self._series.apply(
            col(self._series.name()).struct().json_encode()
        )


@fieldwise_init
struct SeriesArr(Copyable):
    """Fixed-size array operations: the `Expr.arr()` methods over this series."""

    var _series: Series

    def to_list(self) raises -> Series:
        """See `Expr.arr().to_list`."""
        return self._series.apply(col(self._series.name()).arr().to_list())

    def len(self) raises -> Series:
        """See `Expr.arr().len`."""
        return self._series.apply(col(self._series.name()).arr().len())

    def get(self, index: Int, *, null_on_oob: Bool = False) raises -> Series:
        """See `Expr.arr().get`."""
        return self._series.apply(
            col(self._series.name()).arr().get(index, null_on_oob=null_on_oob)
        )

    def first(self) raises -> Series:
        """See `Expr.arr().first`."""
        return self._series.apply(col(self._series.name()).arr().first())

    def last(self) raises -> Series:
        """See `Expr.arr().last`."""
        return self._series.apply(col(self._series.name()).arr().last())

    def contains(self, item: Expr) raises -> Series:
        """See `Expr.arr().contains`."""
        return self._series.apply(col(self._series.name()).arr().contains(item))

    def contains(self, value: String) raises -> Series:
        """See `Expr.arr().contains`."""
        return self._series.apply(
            col(self._series.name()).arr().contains(value)
        )

    def contains(self, value: Bool) raises -> Series:
        """See `Expr.arr().contains`."""
        return self._series.apply(
            col(self._series.name()).arr().contains(value)
        )

    def contains(self, value: Int) raises -> Series:
        """See `Expr.arr().contains`."""
        return self._series.apply(
            col(self._series.name()).arr().contains(value)
        )

    def contains(self, value: Int64) raises -> Series:
        """See `Expr.arr().contains`."""
        return self._series.apply(
            col(self._series.name()).arr().contains(value)
        )

    def contains(self, value: Float64) raises -> Series:
        """See `Expr.arr().contains`."""
        return self._series.apply(
            col(self._series.name()).arr().contains(value)
        )

    def count_matches(self, item: Expr) raises -> Series:
        """See `Expr.arr().count_matches`."""
        return self._series.apply(
            col(self._series.name()).arr().count_matches(item)
        )

    def count_matches(self, value: String) raises -> Series:
        """See `Expr.arr().count_matches`."""
        return self._series.apply(
            col(self._series.name()).arr().count_matches(value)
        )

    def join(
        self,
        separator: String,
        ignore_nulls: Bool = True,
    ) raises -> Series:
        """See `Expr.arr().join`."""
        return self._series.apply(
            col(self._series.name()).arr().join(separator, ignore_nulls)
        )

    def dot(self, other: Expr) raises -> Series:
        """See `Expr.arr().dot`."""
        return self._series.apply(col(self._series.name()).arr().dot(other))

    def sort(
        self,
        descending: Bool = False,
        nulls_last: Bool = False,
    ) raises -> Series:
        """See `Expr.arr().sort`."""
        return self._series.apply(
            col(self._series.name()).arr().sort(descending, nulls_last)
        )

    def reverse(self) raises -> Series:
        """See `Expr.arr().reverse`."""
        return self._series.apply(col(self._series.name()).arr().reverse())

    def shift(self, n: Int = 1) raises -> Series:
        """See `Expr.arr().shift`."""
        return self._series.apply(col(self._series.name()).arr().shift(n))

    def sum(self) raises -> Series:
        """See `Expr.arr().sum`."""
        return self._series.apply(col(self._series.name()).arr().sum())

    def min(self) raises -> Series:
        """See `Expr.arr().min`."""
        return self._series.apply(col(self._series.name()).arr().min())

    def max(self) raises -> Series:
        """See `Expr.arr().max`."""
        return self._series.apply(col(self._series.name()).arr().max())

    def mean(self) raises -> Series:
        """See `Expr.arr().mean`."""
        return self._series.apply(col(self._series.name()).arr().mean())

    def median(self) raises -> Series:
        """See `Expr.arr().median`."""
        return self._series.apply(col(self._series.name()).arr().median())

    def std(self, ddof: Int = 1) raises -> Series:
        """See `Expr.arr().std`."""
        return self._series.apply(col(self._series.name()).arr().std(ddof))

    def var(self, ddof: Int = 1) raises -> Series:
        """See `Expr.arr().var`."""
        return self._series.apply(col(self._series.name()).arr().var(ddof))

    def any(self) raises -> Series:
        """See `Expr.arr().any`."""
        return self._series.apply(col(self._series.name()).arr().any())

    def all(self) raises -> Series:
        """See `Expr.arr().all`."""
        return self._series.apply(col(self._series.name()).arr().all())

    def arg_min(self) raises -> Series:
        """See `Expr.arr().arg_min`."""
        return self._series.apply(col(self._series.name()).arr().arg_min())

    def arg_max(self) raises -> Series:
        """See `Expr.arr().arg_max`."""
        return self._series.apply(col(self._series.name()).arr().arg_max())

    def unique(self, maintain_order: Bool = False) raises -> Series:
        """See `Expr.arr().unique`."""
        return self._series.apply(
            col(self._series.name()).arr().unique(maintain_order)
        )

    def n_unique(self) raises -> Series:
        """See `Expr.arr().n_unique`."""
        return self._series.apply(col(self._series.name()).arr().n_unique())

    def to_struct(self, fields: List[String]) raises -> Series:
        """See `Expr.arr().to_struct`."""
        return self._series.apply(
            col(self._series.name()).arr().to_struct(fields)
        )

    def explode(
        self,
        *,
        empty_as_null: Bool = False,
        keep_nulls: Bool = True,
    ) raises -> Series:
        """See `Expr.arr().explode`."""
        return self._series.apply(
            col(self._series.name())
            .arr()
            .explode(empty_as_null=empty_as_null, keep_nulls=keep_nulls)
        )


@fieldwise_init
struct SeriesBin(Copyable):
    """Binary operations: the `Expr.bin()` methods over this series."""

    var _series: Series

    def contains(self, literal: List[UInt8]) raises -> Series:
        """See `Expr.bin().contains`."""
        return self._series.apply(
            col(self._series.name()).bin().contains(literal)
        )

    def contains(self, literal: String) raises -> Series:
        """See `Expr.bin().contains`."""
        return self._series.apply(
            col(self._series.name()).bin().contains(literal)
        )

    def starts_with(self, prefix: List[UInt8]) raises -> Series:
        """See `Expr.bin().starts_with`."""
        return self._series.apply(
            col(self._series.name()).bin().starts_with(prefix)
        )

    def starts_with(self, prefix: String) raises -> Series:
        """See `Expr.bin().starts_with`."""
        return self._series.apply(
            col(self._series.name()).bin().starts_with(prefix)
        )

    def ends_with(self, suffix: List[UInt8]) raises -> Series:
        """See `Expr.bin().ends_with`."""
        return self._series.apply(
            col(self._series.name()).bin().ends_with(suffix)
        )

    def ends_with(self, suffix: String) raises -> Series:
        """See `Expr.bin().ends_with`."""
        return self._series.apply(
            col(self._series.name()).bin().ends_with(suffix)
        )

    def size(self, unit: String = "b") raises -> Series:
        """See `Expr.bin().size`."""
        return self._series.apply(col(self._series.name()).bin().size(unit))

    def slice(self, offset: Int, length: Int = -1) raises -> Series:
        """See `Expr.bin().slice`."""
        return self._series.apply(
            col(self._series.name()).bin().slice(offset, length)
        )

    def head(self, n: Int = 5) raises -> Series:
        """See `Expr.bin().head`."""
        return self._series.apply(col(self._series.name()).bin().head(n))

    def tail(self, n: Int = 5) raises -> Series:
        """See `Expr.bin().tail`."""
        return self._series.apply(col(self._series.name()).bin().tail(n))

    def get(self, index: Int, *, null_on_oob: Bool = False) raises -> Series:
        """See `Expr.bin().get`."""
        return self._series.apply(
            col(self._series.name()).bin().get(index, null_on_oob=null_on_oob)
        )

    def encode(self, encoding: String) raises -> Series:
        """See `Expr.bin().encode`."""
        return self._series.apply(
            col(self._series.name()).bin().encode(encoding)
        )

    def decode(self, encoding: String, strict: Bool = True) raises -> Series:
        """See `Expr.bin().decode`."""
        return self._series.apply(
            col(self._series.name()).bin().decode(encoding, strict)
        )
